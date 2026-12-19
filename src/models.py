"""Pydantic request and response schemas for the retrieval API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class MetadataFilter(BaseModel):
    """Strict multi-tenant metadata filter."""

    tenant_id: int = Field(..., ge=1, description="Mandatory tenant identifier for isolation")
    department: Optional[str] = Field(default=None, description="e.g., CS, EE, Finance, Legal")
    doc_type: Optional[str] = Field(default=None, description="e.g., policy, syllabus, circular")
    access_level: Optional[str] = Field(
        default=None, description="public, internal, faculty, or restricted"
    )
    academic_year: Optional[int] = Field(default=None, ge=2015, le=2030)


class SearchRequest(BaseModel):
    """Base search request."""

    filters: MetadataFilter
    top_k: int = Field(default=10, ge=1, le=100)
    filter_mode: Literal["pre", "post"] = Field(
        default="pre", description="Pre-filter (strict isolation) or post-filter (benchmarking)"
    )
    oversample_factor: int = Field(default=10, ge=1, le=100)


class DenseSearchRequest(SearchRequest):
    """Dense pgvector similarity search request."""

    query_embedding: list[float] = Field(..., min_length=1)
    ef_search: Optional[int] = Field(default=None, ge=1, le=1000)
    probes: Optional[int] = Field(default=None, ge=1, le=1000)


class SparseSearchRequest(SearchRequest):
    """Sparse full-text lexical search request."""

    query_text: str = Field(..., min_length=1)


class HybridSearchRequest(SearchRequest):
    """Hybrid dense + sparse retrieval request."""

    query_text: str = Field(..., min_length=1)
    query_embedding: list[float] = Field(..., min_length=1)
    fusion_mode: Literal["rrf", "weighted"] = Field(default="rrf")
    rrf_k: int = Field(default=60, ge=1, le=500)
    alpha: float = Field(default=0.6, ge=0.0, le=1.0, description="Weight for dense score")
    candidate_limit: int = Field(default=50, ge=10, le=500)
    ef_search: Optional[int] = Field(default=None, ge=1, le=1000)


class SearchHit(BaseModel):
    """Single retrieved chunk result."""

    chunk_id: int
    doc_id: int
    tenant_id: int
    department: str
    doc_type: str
    access_level: str
    academic_year: int
    content: str
    score: float
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None


class LatencyBreakdown(BaseModel):
    """Execution time breakdown in milliseconds."""

    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    fusion_ms: float = 0.0
    total_ms: float


class SearchResponse(BaseModel):
    """Standardized search API response."""

    strategy: str
    filter_mode: str
    total_hits: int
    latency: LatencyBreakdown
    results: list[SearchHit]


class IngestChunk(BaseModel):
    """Single chunk payload for batch ingestion."""

    department: str
    doc_type: str
    access_level: Literal["public", "internal", "faculty", "restricted"] = "internal"
    academic_year: int = Field(..., ge=2015, le=2030)
    title: str = Field(default="Untitled Document")
    content: str = Field(..., min_length=1)
    embedding: list[float] = Field(..., min_length=1)


class IngestRequest(BaseModel):
    """Tenant-scoped batch ingestion request."""

    tenant_id: int = Field(..., ge=1)
    chunks: list[IngestChunk] = Field(..., min_length=1, max_length=500)


class IngestResponse(BaseModel):
    """Ingestion confirmation payload."""

    tenant_id: int
    inserted_documents: int
    inserted_chunks: int
