"""SQL WHERE clause builder for strict multi-tenant metadata pre-filtering."""

from __future__ import annotations

from typing import Any

from src.models import MetadataFilter


def build_filter_clause(
    filters: MetadataFilter,
    start_idx: int = 2,
) -> tuple[str, list[Any]]:
    """Build parameterized SQL WHERE clause enforcing mandatory tenant_id isolation."""
    clauses = [f"tenant_id = ${start_idx}"]
    params: list[Any] = [filters.tenant_id]
    idx = start_idx + 1

    if filters.department is not None:
        clauses.append(f"department = ${idx}")
        params.append(filters.department)
        idx += 1

    if filters.doc_type is not None:
        clauses.append(f"doc_type = ${idx}")
        params.append(filters.doc_type)
        idx += 1

    if filters.access_level is not None:
        clauses.append(f"access_level = ${idx}")
        params.append(filters.access_level)
        idx += 1

    if filters.academic_year is not None:
        clauses.append(f"academic_year = ${idx}")
        params.append(filters.academic_year)
        idx += 1

    return " AND ".join(clauses), params
