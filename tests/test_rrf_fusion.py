"""Unit tests for Reciprocal Rank Fusion (RRF) and weighted score fusion."""

from src.models import SearchHit
from src.retrieval.hybrid import reciprocal_rank_fusion, weighted_score_fusion


def _make_hit(chunk_id: int, score: float, tenant_id: int = 1) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id=chunk_id,
        tenant_id=tenant_id,
        department="CS",
        doc_type="policy",
        access_level="internal",
        academic_year=2026,
        content=f"chunk {chunk_id}",
        score=score,
        dense_score=score,
    )


def test_rrf_promotes_overlap_document() -> None:
    dense = [_make_hit(1, 0.95), _make_hit(2, 0.90), _make_hit(3, 0.85)]
    sparse = [_make_hit(2, 0.80), _make_hit(4, 0.70), _make_hit(1, 0.60)]

    fused = reciprocal_rank_fusion(dense, sparse, k=60, top_k=3)
    assert len(fused) == 3
    assert {h.chunk_id for h in fused[:2]} == {1, 2}


def test_weighted_fusion_respects_alpha() -> None:
    dense = [_make_hit(10, 1.0), _make_hit(20, 0.1)]
    sparse = [_make_hit(20, 1.0), _make_hit(10, 0.1)]

    dense_heavy = weighted_score_fusion(dense, sparse, alpha=0.9, top_k=2)
    assert dense_heavy[0].chunk_id == 10

    sparse_heavy = weighted_score_fusion(dense, sparse, alpha=0.1, top_k=2)
    assert sparse_heavy[0].chunk_id == 20
