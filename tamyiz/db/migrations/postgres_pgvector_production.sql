-- PostgreSQL 16 + pgvector Production Reference Migration
-- Run on Cloud SQL / PostgreSQL when deploying with TAMYIZ_DATABASE_URL=postgresql://...

CREATE EXTENSION IF NOT EXISTS vector;

-- Enables native HNSW cosine similarity indexing on document_chunks:
-- ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS embedding vector(768);
-- CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
--   ON document_chunks USING hnsw (embedding vector_cosine_ops);

-- Optional Row-Level Security (RLS) policy template for defense-in-depth:
-- ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
-- CREATE POLICY tenant_isolation_documents ON documents
--   USING (tenant_id = current_setting('app.current_tenant_id', true));

