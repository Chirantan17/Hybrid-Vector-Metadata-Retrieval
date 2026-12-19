-- 03_indexes_ivfflat.sql
-- IVFFlat index variants (run ANALYZE after bulk loading before creating IVFFlat)

ANALYZE document_chunks;

DROP INDEX IF EXISTS idx_chunks_embedding_ivfflat_100;
DROP INDEX IF EXISTS idx_chunks_embedding_ivfflat_1000;

-- For 10k-100k rows (~sqrt(N) lists)
CREATE INDEX idx_chunks_embedding_ivfflat_100
    ON document_chunks USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- For 1M rows (uncomment for full 1M-scale tier)
-- CREATE INDEX idx_chunks_embedding_ivfflat_1000
--     ON document_chunks USING ivfflat (embedding vector_cosine_ops)
--     WITH (lists = 1000);
