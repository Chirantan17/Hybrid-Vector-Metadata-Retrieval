-- 01_init_schema.sql
-- Multi-tenant institutional portal schema for Hybrid Vector & Metadata Retrieval

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS tenants (
    tenant_id   INT PRIMARY KEY,
    org_name    TEXT NOT NULL,
    tier        TEXT NOT NULL CHECK (tier IN ('enterprise', 'standard', 'starter')),
    region      TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id         BIGSERIAL PRIMARY KEY,
    tenant_id      INT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    department     TEXT NOT NULL,
    doc_type       TEXT NOT NULL,
    access_level   TEXT NOT NULL CHECK (access_level IN ('public', 'internal', 'faculty', 'restricted')),
    academic_year  INT NOT NULL CHECK (academic_year BETWEEN 2015 AND 2030),
    language       TEXT NOT NULL DEFAULT 'en',
    title          TEXT NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id       BIGSERIAL PRIMARY KEY,
    doc_id         BIGINT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    tenant_id      INT NOT NULL,
    department     TEXT NOT NULL,
    doc_type       TEXT NOT NULL,
    access_level   TEXT NOT NULL,
    academic_year  INT NOT NULL,
    content        TEXT NOT NULL,
    tsv            TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    embedding      VECTOR(384) NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Composite B-tree indexes for strict multi-tenant pre-filtering
CREATE INDEX IF NOT EXISTS idx_chunks_tenant_doc_year
    ON document_chunks (tenant_id, doc_type, academic_year);

CREATE INDEX IF NOT EXISTS idx_chunks_tenant_dept_access
    ON document_chunks (tenant_id, department, access_level);

CREATE INDEX IF NOT EXISTS idx_chunks_access_level
    ON document_chunks (access_level);

-- Sparse / Lexical GIN index for full-text search
CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
    ON document_chunks USING GIN (tsv);
