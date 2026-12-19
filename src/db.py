"""Async PostgreSQL connection pool and health checks."""

from __future__ import annotations

import logging
from typing import Optional

import asyncpg
from pgvector.asyncpg import register_vector

from src.config import settings

logger = logging.getLogger(__name__)

_pool: Optional[asyncpg.Pool] = None


async def _init_connection(conn: asyncpg.Connection) -> None:
    """Register pgvector codec on every new pooled connection."""
    await register_vector(conn)


async def init_pool() -> asyncpg.Pool:
    """Initialize the global asyncpg connection pool."""
    global _pool
    if _pool is None:
        logger.info("Initializing asyncpg pool...")
        _pool = await asyncpg.create_pool(
            dsn=settings.database_url,
            min_size=settings.db_pool_min_size,
            max_size=settings.db_pool_max_size,
            init=_init_connection,
        )
    return _pool


async def close_pool() -> None:
    """Close the global asyncpg connection pool cleanly."""
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
        logger.info("Closed asyncpg pool.")


def get_pool() -> asyncpg.Pool:
    """Return active connection pool or raise if uninitialized."""
    if _pool is None:
        raise RuntimeError("Database pool is not initialized. Call init_pool() first.")
    return _pool


async def check_health() -> dict[str, object]:
    """Verify PostgreSQL connectivity and pgvector extension readiness."""
    pool = get_pool()
    async with pool.acquire() as conn:
        pg_version = await conn.fetchval("SELECT version();")
        has_vector = await conn.fetchval(
            "SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector');"
        )
        chunk_count = await conn.fetchval(
            "SELECT reltuples::bigint FROM pg_class WHERE relname = 'document_chunks';"
        )
    return {
        "status": "ok" if has_vector else "degraded",
        "pgvector_enabled": bool(has_vector),
        "approx_chunks": max(int(chunk_count or 0), 0),
        "postgres_version": str(pg_version).split(" on ")[0],
    }
