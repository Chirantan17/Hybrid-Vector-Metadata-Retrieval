"""FastAPI serving layer for the Hybrid Vector & Metadata Retrieval Engine."""

from __future__ import annotations

from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException

from src.db import check_health, close_pool, get_pool, init_pool
from src.models import (
    DenseSearchRequest,
    HybridSearchRequest,
    IngestRequest,
    IngestResponse,
    LatencyBreakdown,
    SearchResponse,
    SparseSearchRequest,
)
from src.retrieval.dense import dense_search
from src.retrieval.hybrid import hybrid_search
from src.retrieval.sparse import sparse_search


@asynccontextmanager
async def lifespan(_: FastAPI):
    await init_pool()
    try:
        yield
    finally:
        await close_pool()


app = FastAPI(
    title="Hybrid Vector & Metadata Retrieval Engine",
    version="0.1.0",
    description="Multi-tenant institutional portal retrieval API powered by PostgreSQL + pgvector.",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, object]:
    """Check PostgreSQL and pgvector readiness."""
    try:
        return await check_health()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc


@app.post("/v1/ingest", response_model=IngestResponse)
async def ingest(payload: IngestRequest) -> IngestResponse:
    """Batch upsert documents and chunks scoped to a single tenant."""
    pool = get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            inserted_docs = 0
            inserted_chunks = 0
            for item in payload.chunks:
                doc_id = await conn.fetchval(
                    """
                    INSERT INTO documents (tenant_id, department, doc_type, access_level, academic_year, title)
                    VALUES ($1, $2, $3, $4, $5, $6)
                    RETURNING doc_id;
                    """,
                    payload.tenant_id,
                    item.department,
                    item.doc_type,
                    item.access_level,
                    item.academic_year,
                    item.title,
                )
                vec = np.array(item.embedding, dtype=np.float32)
                await conn.execute(
                    """
                    INSERT INTO document_chunks (doc_id, tenant_id, department, doc_type, access_level, academic_year, content, embedding)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8);
                    """,
                    doc_id,
                    payload.tenant_id,
                    item.department,
                    item.doc_type,
                    item.access_level,
                    item.academic_year,
                    item.content,
                    vec,
                )
                inserted_docs += 1
                inserted_chunks += 1

    return IngestResponse(
        tenant_id=payload.tenant_id,
        inserted_documents=inserted_docs,
        inserted_chunks=inserted_chunks,
    )


@app.post("/v1/search/dense", response_model=SearchResponse)
async def search_dense(req: DenseSearchRequest) -> SearchResponse:
    """Dense pgvector cosine similarity search."""
    pool = get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            hits, dense_ms = await dense_search(
                conn=conn,
                query_embedding=req.query_embedding,
                filters=req.filters,
                top_k=req.top_k,
                filter_mode=req.filter_mode,
                oversample_factor=req.oversample_factor,
                ef_search=req.ef_search,
                probes=req.probes,
            )
    return SearchResponse(
        strategy="dense",
        filter_mode=req.filter_mode,
        total_hits=len(hits),
        latency=LatencyBreakdown(dense_ms=round(dense_ms, 3), total_ms=round(dense_ms, 3)),
        results=hits,
    )


@app.post("/v1/search/sparse", response_model=SearchResponse)
async def search_sparse(req: SparseSearchRequest) -> SearchResponse:
    """Sparse lexical full-text search using PostgreSQL tsvector + GIN."""
    pool = get_pool()
    async with pool.acquire() as conn:
        hits, sparse_ms = await sparse_search(
            conn=conn,
            query_text=req.query_text,
            filters=req.filters,
            top_k=req.top_k,
        )
    return SearchResponse(
        strategy="sparse",
        filter_mode="pre",
        total_hits=len(hits),
        latency=LatencyBreakdown(sparse_ms=round(sparse_ms, 3), total_ms=round(sparse_ms, 3)),
        results=hits,
    )


@app.post("/v1/search/hybrid", response_model=SearchResponse)
async def search_hybrid(req: HybridSearchRequest) -> SearchResponse:
    """Hybrid dense + sparse search with RRF or weighted score fusion."""
    pool = get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            hits, timings = await hybrid_search(
                conn=conn,
                query_text=req.query_text,
                query_embedding=req.query_embedding,
                filters=req.filters,
                top_k=req.top_k,
                candidate_limit=req.candidate_limit,
                fusion_mode=req.fusion_mode,
                rrf_k=req.rrf_k,
                alpha=req.alpha,
                filter_mode=req.filter_mode,
                oversample_factor=req.oversample_factor,
                ef_search=req.ef_search,
            )
    return SearchResponse(
        strategy=f"hybrid_{req.fusion_mode}",
        filter_mode=req.filter_mode,
        total_hits=len(hits),
        latency=LatencyBreakdown(**timings),
        results=hits,
    )
