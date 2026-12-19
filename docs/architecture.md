# Architecture & Design Choices

## High-Level Design (HLD)

```text
+------------------------------------------------------------------------------+
| 1. OFFLINE INGESTION & GPU ENCODING LAYER                                    |
|                                                                              |
|  wikimedia/wikipedia (20231101.en, streaming)                                |
|        |                                                                     |
|        v  (~180-word overlapping chunks, 30-word overlap, 50 tenants)        |
|  all-MiniLM-L6-v2 (RTX 3070 CUDA 12.6 + FP16, batch=512, L2-normalized)     |
|        |  ~1,501 chunks/sec (1M chunks in 667.1s)                            |
|        v  (psycopg v3 copy.write_row() — escapes UTF-8/backslashes safely)   |
+------------------------------------------------------------------------------+
                                     |
                                     v
+------------------------------------------------------------------------------+
| 2. ONLINE RETRIEVAL & STORAGE LAYER (FastAPI + PostgreSQL 16.16 / pgvector)  |
|                                                                              |
|  Client Query ---> FastAPI (/v1/search/hybrid, asyncpg pool)                 |
|                         |                                                    |
|          +--------------+--------------+                                     |
|          |                             |                                     |
|          v                             v                                     |
|   Dense Branch                  Sparse Branch                                |
|   (Mandatory tenant_id          (Mandatory tenant_id                         |
|    B-tree pre-filter +           B-tree pre-filter +                         |
|    HNSW cosine scan)             tsvector + GIN index)                       |
|          |                             |                                     |
|          +--------------+--------------+                                     |
|                         v                                                    |
|            Reciprocal Rank Fusion (RRF, k=60)                                |
|            score = 1/(k + r_dense) + 1/(k + r_sparse)                        |
+------------------------------------------------------------------------------+
                                     |
                                     v
+------------------------------------------------------------------------------+
| 3. DOWNSTREAM LLM / RAG LAYER                                                |
|    Top-K tenant-isolated, semantically + lexically ranked chunks             |
|    (0.0% zero-result rate, zero cross-tenant leakage)                        |
+------------------------------------------------------------------------------+
```

### How Each Scale Tier Maps to System Bottlenecks
- **10k (`document_chunks`, `vector(384)`):** Fits completely inside OS/PostgreSQL cache; validates API contracts, RRF fusion, and pre-filter vs. post-filter semantics.
- **100k (`document_chunks`, `vector(384)`):** Exposes real ANN index tradeoffs—HNSW (`2.35ms` p50, **0.962 R@10**) outperforms IVFFlat (`lists=316`, `3.40ms` p50, **0.872 R@10**) on `broad_tenant`.
- **1M (`document_chunks_1m`, `halfvec(384)`):** Exposes memory & build-time bottlenecks—moving to `halfvec(384)` cuts raw vector storage roughly in half, and bumping Docker `shm_size` to `4gb` with `maintenance_work_mem='3GB'` prevents disk spill during parallel HNSW index construction.

---

## Design Choices: Why This Isn't Just SQL

| Dimension | Naive SQL + Post-Filtering | Our AI Systems Design | Empirical Justification |
| :--- | :--- | :--- | :--- |
| **Representation** | `ILIKE` / exact keyword match | `all-MiniLM-L6-v2` (384-D, L2-norm, FP16 CUDA) | Captures semantic meaning alongside `tsvector` exact acronyms/keywords; RTX 3070 encodes 1M chunks in 11.1 min (`1,501 chunks/sec`). |
| **Vector Precision** | `float32` (`vector(384)`) | `halfvec(384)` (16-bit float) for 1M tier | Cuts vector & HNSW index RAM roughly in half while keeping cosine ranking nearly identical. |
| **ANN Search Strategy** | Exact sequential scan or un-tuned post-filter | `HNSW` (`m=16, ef_construction=64`, `ef_search=40–200`) vs. `IVFFlat` (`lists=316`) | At 100k `broad_tenant`, HNSW hits **0.962–0.974 R@10** (`2.35–4.74ms` p50) vs. IVFFlat's **0.872 R@10**. Without an index at 1M, post-filter scans spiked to `393–414ms` p50. |
| **Ranking & Fusion** | Single distance or single lexical score | Reciprocal Rank Fusion (`RRF`, `k=60`) | Combines dense semantic rank and sparse `ts_rank_cd` rank without brittle cross-modal score calibration; adds only ~1.5–2ms overhead at 10k. |
| **Tenant Isolation** | Global top-K then `WHERE tenant_id = ?` | Mandatory `tenant_id` pre-filter + composite B-trees | Post-filtering collapsed to **0.003 R@10 / 98.0% zero-result rate** on synthetic ~0.5% selectivity and **0.764–0.840 R@10** on real 100k data; strict pre-filtering maintains `0.964–1.000 R@10` with `0.0%` zero-result rate. |
| **Bulk Ingestion** | Raw text `COPY` (fragile escaping) | `psycopg` v3 `copy.write_row()` | Fixed PostgreSQL UTF-8 octal escape failures (`\1130` in Wikipedia prose); cleanly loaded 1M rows in **394.69s** (`~2,534 rows/sec`). |
