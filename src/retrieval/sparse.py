"""Sparse lexical search using PostgreSQL tsvector + GIN + ts_rank_cd."""

from __future__ import annotations

import time

import asyncpg

from src.models import MetadataFilter, SearchHit
from src.retrieval.filters import build_filter_clause


async def sparse_search(
    conn: asyncpg.Connection,
    query_text: str,
    filters: MetadataFilter,
    top_k: int = 10,
) -> tuple[list[SearchHit], float]:
    """Execute full-text lexical search scoped to the requesting tenant."""
    t0 = time.perf_counter()
    where_sql, filter_params = build_filter_clause(filters, start_idx=2)

    sql = f"""
        SELECT chunk_id, doc_id, tenant_id, department, doc_type,
               access_level, academic_year, content,
               ts_rank_cd(tsv, plainto_tsquery('english', $1)) AS score
        FROM document_chunks
        WHERE {where_sql}
          AND tsv @@ plainto_tsquery('english', $1)
        ORDER BY score DESC
        LIMIT ${len(filter_params) + 2};
    """
    rows = await conn.fetch(sql, query_text, *filter_params, top_k)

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
            sparse_score=float(r["score"]),
        )
        for r in rows
    ]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return hits, elapsed_ms
