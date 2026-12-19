-- Separate 1M-scale table using pgvector halfvec(384) to cut vector & HNSW RAM roughly in half.
CREATE TABLE IF NOT EXISTS document_chunks_1m (
    chunk_id      BIGSERIAL PRIMARY KEY,
    doc_id        BIGINT NOT NULL,
    tenant_id     INT NOT NULL,
    department    TEXT NOT NULL,
    doc_type      TEXT NOT NULL,
    access_level  TEXT NOT NULL,
    academic_year INT NOT NULL,
    content       TEXT NOT NULL,
    embedding     halfvec(384) NOT NULL,
    tsv           tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);

-- Composite B-tree indexes for strict multi-tenant pre-filtering
CREATE INDEX IF NOT EXISTS idx_chunks_1m_tenant_dept_type_yr
    ON document_chunks_1m (tenant_id, department, doc_type, academic_year);

CREATE INDEX IF NOT EXISTS idx_chunks_1m_tenant_type_yr
    ON document_chunks_1m (tenant_id, doc_type, academic_year);

-- Sparse lexical GIN index
CREATE INDEX IF NOT EXISTS idx_chunks_1m_tsv_gin
    ON document_chunks_1m USING gin (tsv);
