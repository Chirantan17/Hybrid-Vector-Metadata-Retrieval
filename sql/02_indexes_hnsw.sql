-- 02_indexes_hnsw.sql
-- HNSW index variants for pgvector cosine distance search

DROP INDEX IF EXISTS idx_chunks_embedding_hnsw_m16_ef64;
DROP INDEX IF EXISTS idx_chunks_embedding_hnsw_m32_ef128;

-- Baseline balanced HNSW index (m=16, ef_construction=64)
CREATE INDEX idx_chunks_embedding_hnsw_m16_ef64
    ON document_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- High-recall HNSW index (uncomment to benchmark vs baseline)
-- CREATE INDEX idx_chunks_embedding_hnsw_m32_ef128
--     ON document_chunks USING hnsw (embedding vector_cosine_ops)
--     WITH (m = 32, ef_construction = 128);
