"""Unit tests verifying strict multi-tenant filter construction."""

from src.models import MetadataFilter
from src.retrieval.filters import build_filter_clause


def test_tenant_id_always_present() -> None:
    flt = MetadataFilter(tenant_id=7)
    sql, params = build_filter_clause(flt, start_idx=2)
    assert sql == "tenant_id = $2"
    assert params == [7]


def test_combined_metadata_filters() -> None:
    flt = MetadataFilter(
        tenant_id=3,
        department="CS",
        doc_type="syllabus",
        access_level="faculty",
        academic_year=2026,
    )
    sql, params = build_filter_clause(flt, start_idx=2)
    assert "tenant_id = $2" in sql
    assert "department = $3" in sql
    assert "doc_type = $4" in sql
    assert "access_level = $5" in sql
    assert "academic_year = $6" in sql
    assert params == [3, "CS", "syllabus", "faculty", 2026]
