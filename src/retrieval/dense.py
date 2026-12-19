"""Dense pgvector cosine similarity search (pre-filtering and post-filtering)."""

from __future__ import annotations

import time
from typing import Optional

import asyncpg
import numpy as np

from src.models import MetadataFilter, SearchHit
from src.retrieval.filters import build_filter_clause


async def dense_search(
    conn: asyncpg.Connection,
    query_embedding: list[float],
    filters: MetadataFilter,
    top_k: int = 10,
    filter_mode: str = "pre",
    oversample_factor: int = 10,
    ef_search: Optional[int] = None,
    probes: Optional[int] = None,
) -> tuple[list[SearchHit], float]:
    """Execute pgvector cosine distance search with optional HNSW/IVFFlat tuning."""
    t0 = time.perf_counter()
    vec = np.array(query_embedding, dtype=np.float32)

    if ef_search is not None:
        await conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)};")
    if probes is not None:
        await conn.execute(f"SET LOCAL ivfflat.probes = {int(probes)};")

    where_sql, filter_params = build_filter_clause(filters, start_idx=2)

    if filter_mode == "post":
        fetch_limit = top_k * oversample_factor
        sql = f"""
            WITH candidates AS (
                SELECT chunk_id, doc_id, tenant_id, department, doc_type,
                       access_level, academic_year, content,
                       1 - (embedding <=> $1) AS score
                FROM document_chunks
                ORDER BY embedding <=> $1
                LIMIT ${len(filter_params) + 2}
            )
            SELECT * FROM candidates
            WHERE {where_sql}
            LIMIT ${len(filter_params) + 3};
        """
        rows = await conn.fetch(sql, vec, *filter_params, fetch_limit, top_k)
    else:
        sql = f"""
            SELECT chunk_id, doc_id, tenant_id, department, doc_type,
                   access_level, academic_year, content,
                   1 - (embedding <=> $1) AS score
            FROM document_chunks
            WHERE {where_sql}
            ORDER BY embedding <=> $1
            LIMIT ${len(filter_params) + 2};
        """
        rows = await conn.fetch(sql, vec, *filter_params, top_k)

    hits = [
        SearchHit(
            chunk_id=r["chunk_id"],
            doc_id=r["doc_id"],
            tenant_id=r["tenant_id"],
            department=r["department"],
            doc_type=r["doc_type"],
            access_level=r["access_level"],
            academic_year=r["academic_year"],
            content=r["content"],
            score=float(r["score"]),
            dense_score=float(r["score"]),
        )
        for r in rows
    ]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return hits, elapsed_ms
