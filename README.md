# Hybrid Vector & Metadata Retrieval Engine

## Executive Summary (Why This Exists)

This repository is an **independent, clean-room R&D benchmark reproduction** built on public data (wikimedia/wikipedia + all-MiniLM-L6-v2) evaluating whether **PostgreSQL 16 + `pgvector`** can replace a separate managed vector database for **multi-tenant institutional document portals**.

Instead of introducing a second datastore with dual-write drift, extra cloud spend, and cross-service consistency bugs, this prototype keeps dense embeddings, sparse lexical indexes (`tsvector` + GIN), and relational tenant metadata inside a single transactional PostgreSQL instance. The goal is to proveâ€”using real Wikipedia corpora and real `all-MiniLM-L6-v2` embeddings across `10k`, `100k`, and `1M` scalesâ€”three engineering claims:
1. **Zero cross-tenant leaks:** Strict `tenant_id` pre-filtering guarantees tenant isolation at query time.
2. **Cost & RAM efficiency:** Switching to `halfvec(384)` (16-bit float) cuts vector and HNSW graph memory roughly in half at 1M scale.
3. **Single-DB operational simplicity:** Sub-10ms dense/hybrid retrieval with transactional consistency and standard PostgreSQL tooling.

---

## Verified Local Benchmarks (Real Data: `wikimedia/wikipedia`, `all-MiniLM-L6-v2`)

| Tier | Table / Storage | Rows | GPU Encode Throughput | Bulk Load (`copy.write_row`) | Index | Headline Result (`broad_tenant`) |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **dev** | `document_chunks` (`vector(384)`) | 10,000 | ~38.9 chunks/sec (CPU) | 14.63s (~683 rows/sec) | HNSW (`m=16, ef_c=64`) | `3.34ms` p50, **1.000 R@10** (`ef_search=100`) |
| **mid** | `document_chunks` (`vector(384)`) | 100,000 | ~642â€“663 chunks/sec (RTX 3070 FP16) | 156.28s (~640 rows/sec) | HNSW vs. IVFFlat (`lists=316`) | HNSW: `2.35ms` p50 / **0.962 R@10** (`ef_search=40`) vs. IVFFlat: `3.40ms` p50 / **0.872 R@10** |
| **full** | `document_chunks_1m` (`halfvec(384)`) | 1,000,000 | ~1,501 chunks/sec (RTX 3070 FP16, 667.1s) | 394.69s (~2,534 rows/sec) | HNSW (`halfvec_cosine_ops`, `m=16, ef_c=64`) | Build: **2m 24.7s** (1,116 MB index) | 6.08ms p50, **0.976 R@10** (ef_search=200) |

*Hardware:* Lenovo Legion 5 Pro â€” RTX 3070 Laptop GPU (8GB VRAM, CUDA 12.6 + FP16), PostgreSQL 16.16 + `pgvector` in Docker (`shm_size: '4gb'`, host port `5433`).

See `docs/architecture.md` for design tradeoffs and HLD diagram, and `docs/benchmark_report.md` for full percentile tables.

---

## Architecture & Quickstart

- **FastAPI (`asyncpg` pool):** `GET /health`, `POST /v1/ingest`, `POST /v1/search/dense`, `POST /v1/search/sparse`, `POST /v1/search/hybrid`
- **PostgreSQL 16.16 (`pgvector`):** HNSW / IVFFlat cosine distance + `tsvector` GIN full-text search + composite B-tree pre-filters (`(tenant_id, department, doc_type, academic_year)`)

```powershell
# 1. Start PostgreSQL 16 (pgvector) + FastAPI
docker compose up -d --build

# 2. Run real ingestion, GPU embedding, and COPY bulk load
python -m src.ingestion.download_real_corpus --tier mid --output data/real_mid
python -m src.ingestion.embed_real_corpus --data-dir data/real_mid --batch-size 512
python -m src.ingestion.bulk_load --input data/real_mid --dsn "postgresql://postgres:postgres@localhost:5433/hybrid_retrieval"

# 3. Run benchmarks, plot charts, and verify tests
python -m benchmarks.run_benchmarks --data-dir data/real_mid --output-dir benchmarks/results --dsn "postgresql://postgres:postgres@localhost:5433/hybrid_retrieval"
python -m benchmarks.plot_results --input-dir benchmarks/results --output-dir benchmarks/results
python -m pytest -v
```

