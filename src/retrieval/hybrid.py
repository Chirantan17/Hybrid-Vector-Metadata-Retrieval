"""Reciprocal Rank Fusion (RRF) and weighted score fusion for hybrid retrieval."""

from __future__ import annotations

import time
from typing import Optional

import asyncpg

from src.models import MetadataFilter, SearchHit
from src.retrieval.dense import dense_search
from src.retrieval.sparse import sparse_search


def reciprocal_rank_fusion(
    dense_hits: list[SearchHit],
    sparse_hits: list[SearchHit],
    k: int = 60,
    top_k: int = 10,
) -> list[SearchHit]:
    """Combine dense and sparse rankings via Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    hit_map: dict[int, SearchHit] = {}
    dense_scores: dict[int, float] = {}
    sparse_scores: dict[int, float] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + (1.0 / (k + rank))
        hit_map[hit.chunk_id] = hit
        dense_scores[hit.chunk_id] = hit.dense_score if hit.dense_score is not None else hit.score

    for rank, hit in enumerate(sparse_hits, start=1):
        scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + (1.0 / (k + rank))
        if hit.chunk_id not in hit_map:
            hit_map[hit.chunk_id] = hit
        sparse_scores[hit.chunk_id] = hit.sparse_score if hit.sparse_score is not None else hit.score

    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        hit_map[cid].model_copy(
            update={
                "score": float(rrf_score),
                "dense_score": dense_scores.get(cid),
                "sparse_score": sparse_scores.get(cid),
            }
        )
        for cid, rrf_score in ordered
    ]


def weighted_score_fusion(
    dense_hits: list[SearchHit],
    sparse_hits: list[SearchHit],
    alpha: float = 0.6,
    top_k: int = 10,
) -> list[SearchHit]:
    """Combine min-max normalized dense and sparse scores linearly."""
    hit_map: dict[int, SearchHit] = {}
    raw_dense: dict[int, float] = {h.chunk_id: h.score for h in dense_hits}
    raw_sparse: dict[int, float] = {h.chunk_id: h.score for h in sparse_hits}

    for h in dense_hits + sparse_hits:
        hit_map[h.chunk_id] = h

    def _norm(score_map: dict[int, float]) -> dict[int, float]:
        if not score_map:
            return {}
        vals = list(score_map.values())
        mn, mx = min(vals), max(vals)
        if mx == mn:
            return {cid: 1.0 for cid in score_map}
        return {cid: (v - mn) / (mx - mn) for cid, v in score_map.items()}

    n_dense = _norm(raw_dense)
    n_sparse = _norm(raw_sparse)

    fused = {
        cid: alpha * n_dense.get(cid, 0.0) + (1.0 - alpha) * n_sparse.get(cid, 0.0)
        for cid in hit_map
    }
    ordered = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        hit_map[cid].model_copy(
            update={
                "score": float(fscore),
                "dense_score": raw_dense.get(cid),
                "sparse_score": raw_sparse.get(cid),
            }
        )
        for cid, fscore in ordered
    ]


async def hybrid_search(
    conn: asyncpg.Connection,
    query_text: str,
    query_embedding: list[float],
    filters: MetadataFilter,
    top_k: int = 10,
    candidate_limit: int = 50,
    fusion_mode: str = "rrf",
    rrf_k: int = 60,
    alpha: float = 0.6,
    filter_mode: str = "pre",
    oversample_factor: int = 10,
    ef_search: Optional[int] = None,
) -> tuple[list[SearchHit], dict[str, float]]:
    """Run dense + sparse retrieval and fuse rankings."""
    dense_hits, dense_ms = await dense_search(
        conn=conn,
        query_embedding=query_embedding,
        filters=filters,
        top_k=candidate_limit,
        filter_mode=filter_mode,
        oversample_factor=oversample_factor,
        ef_search=ef_search,
    )
    sparse_hits, sparse_ms = await sparse_search(
        conn=conn,
        query_text=query_text,
        filters=filters,
        top_k=candidate_limit,
    )

    t_fuse = time.perf_counter()
    if fusion_mode == "weighted":
        fused = weighted_score_fusion(dense_hits, sparse_hits, alpha=alpha, top_k=top_k)
    else:
        fused = reciprocal_rank_fusion(dense_hits, sparse_hits, k=rrf_k, top_k=top_k)
    fusion_ms = (time.perf_counter() - t_fuse) * 1000.0

    timings = {
        "dense_ms": round(dense_ms, 3),
        "sparse_ms": round(sparse_ms, 3),
        "fusion_ms": round(fusion_ms, 3),
        "total_ms": round(dense_ms + sparse_ms + fusion_ms, 3),
    }
    return fused, timings
