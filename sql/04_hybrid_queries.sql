-- 04_hybrid_queries.sql
-- Reference SQL for Reciprocal Rank Fusion (RRF), Pre-Filtering, and Post-Filtering

-- A. Hybrid Search with Reciprocal Rank Fusion (RRF) and strict tenant pre-filtering
WITH dense AS (
    SELECT
        chunk_id,
        ROW_NUMBER() OVER (ORDER BY embedding <=> $1::vector) AS dense_rank,
        1 - (embedding <=> $1::vector) AS dense_score
    FROM document_chunks
    WHERE tenant_id = $2
      AND ($3::text IS NULL OR department = $3)
      AND ($4::text IS NULL OR doc_type = $4)
      AND ($5::int  IS NULL OR academic_year = $5)
    ORDER BY embedding <=> $1::vector
    LIMIT $6
),
sparse AS (
    SELECT
        chunk_id,
        ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', $7)) DESC) AS sparse_rank,
        ts_rank_cd(tsv, plainto_tsquery('english', $7)) AS sparse_score
    FROM document_chunks
    WHERE tenant_id = $2
      AND ($3::text IS NULL OR department = $3)
      AND ($4::text IS NULL OR doc_type = $4)
      AND ($5::int  IS NULL OR academic_year = $5)
      AND tsv @@ plainto_tsquery('english', $7)
    ORDER BY sparse_score DESC
    LIMIT $6
)
SELECT
    COALESCE(d.chunk_id, s.chunk_id) AS chunk_id,
    COALESCE(1.0 / ($8 + d.dense_rank), 0.0) + COALESCE(1.0 / ($8 + s.sparse_rank), 0.0) AS rrf_score,
    d.dense_score,
    s.sparse_score
FROM dense d
FULL OUTER JOIN sparse s ON d.chunk_id = s.chunk_id
ORDER BY rrf_score DESC
LIMIT $9;

-- B. Post-filtering anti-pattern (kept for recall-collapse benchmarking)
-- Fetches global top-N candidates first, then filters metadata (can yield 0 results under high selectivity)
WITH global_candidates AS (
    SELECT chunk_id, tenant_id, doc_type, academic_year, 1 - (embedding <=> $1::vector) AS dense_score
    FROM document_chunks
    ORDER BY embedding <=> $1::vector
    LIMIT $6
)
SELECT chunk_id, dense_score
FROM global_candidates
WHERE tenant_id = $2
  AND ($4::text IS NULL OR doc_type = $4)
LIMIT $9;
