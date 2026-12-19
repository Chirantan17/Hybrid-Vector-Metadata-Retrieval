# Benchmark Report (Real Data: Wikipedia + all-MiniLM-L6-v2)

## Environment & Hardware
- **Corpus:** `wikimedia/wikipedia` (`20231101.en`) — ~180-word overlapping chunks (30-word overlap) mapped across 50 institutional tenants
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-D, L2-normalized)
- **GPU Encoding:** Lenovo Legion 5 Pro — NVIDIA GeForce RTX 3070 Laptop GPU (8GB VRAM), CUDA 12.6 + FP16 (`~1,501 chunks/sec` on 1M tier)
- **Database:** PostgreSQL 16.16 + `pgvector` (Docker, `shm_size: '4gb'`, host port `5433`)
- **Eval Queries:** 50 queries × 3 selectivity buckets (`high_0.5pct`, `medium_5pct`, `broad_tenant`)

---

## Tier 3: 1,000,000 Real Chunks (`document_chunks_1m`, `halfvec(384)`)
- **GPU Encoding Time:** `667.1s` (~11.1 min, `1,501.0 chunks/sec`)
- **Bulk Load (`copy.write_row`):** `394.69s` (`2,534 rows/sec`)
- **HNSW Index Build (`m=16, ef_construction=64`, `maintenance_work_mem='3GB'`, 4 workers):** **`144.69s` (2m 24.7s)**
- **Storage Footprint:** `heap_size = 1,836 MB` | `hnsw_index_size = 1,116 MB` | `total_table_size = 4,764 MB`

| Bucket | Strategy | p50 (ms) | p95 (ms) | p99 (ms) | Recall@10 | Zero-Result Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `high_0.5pct` | `dense_pre_ef40` | 2.79 | 3.23 | 3.60 | 1.000 | 0.0% |
| `high_0.5pct` | `dense_pre_ef100` | 1.52 | 1.97 | 1.98 | 1.000 | 0.0% |
| `high_0.5pct` | `dense_pre_ef200` | 1.49 | 1.83 | 2.07 | 1.000 | 0.0% |
| `high_0.5pct` | `dense_post_x10` | 12.32 | 19.18 | 22.17 | 0.780 | 2.0% |
| `high_0.5pct` | `sparse_gin` | 2.34 | 6.40 | 9.77 | 0.110 | 4.0% |
| `high_0.5pct` | `hybrid_rrf` | 3.72 | 8.40 | 10.38 | 1.000 | 0.0% |
| `medium_5pct` | `dense_pre_ef40` | 3.96 | 108.52 | 170.18 | 0.914 | 0.0% |
| `medium_5pct` | `dense_pre_ef100` | 5.62 | 70.13 | 86.32 | 0.944 | 0.0% |
| `medium_5pct` | `dense_pre_ef200` | 9.08 | 58.12 | 60.33 | 0.964 | 0.0% |
| `medium_5pct` | `dense_post_x10` | 4.02 | 5.49 | 6.33 | 0.776 | 0.0% |
| `medium_5pct` | `sparse_gin` | 2.22 | 6.17 | 8.20 | 0.110 | 4.0% |
| `medium_5pct` | `hybrid_rrf` | 8.29 | 12.15 | 14.77 | 1.000 | 0.0% |
| `broad_tenant` | `dense_pre_ef40` | 4.19 | 31.50 | 49.94 | 0.908 | 0.0% |
| `broad_tenant` | `dense_pre_ef100` | 5.08 | 14.82 | 26.95 | 0.950 | 0.0% |
| `broad_tenant` | `dense_pre_ef200` | 6.08 | 12.06 | 17.72 | 0.976 | 0.0% |
| `broad_tenant` | `dense_post_x10` | 3.77 | 5.18 | 10.00 | 0.836 | 0.0% |
| `broad_tenant` | `sparse_gin` | 2.35 | 7.92 | 10.78 | 0.110 | 4.0% |
| `broad_tenant` | `hybrid_rrf` | 37.01 | 63.61 | 80.55 | 0.952 | 0.0% |

---

## Tier 2: 100,000 Real Chunks (`document_chunks`, `vector(384)`) — HNSW vs. IVFFlat

| Index (`broad_tenant`) | Strategy | p50 (ms) | p95 (ms) | p99 (ms) | Recall@10 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **HNSW** (`m=16, ef_c=64`) | `dense_pre_ef40` | 2.35 | 12.63 | 18.18 | 0.962 |
| **HNSW** (`m=16, ef_c=64`) | `dense_pre_ef100` | 3.06 | 12.87 | 18.36 | 0.964 |
| **HNSW** (`m=16, ef_c=64`) | `dense_pre_ef200` | 4.74 | 17.79 | 18.67 | 0.974 |
| **IVFFlat** (`lists=316`) | `dense_pre_ef100` | 3.40 | 4.62 | 5.57 | 0.872 |

---

## Artifacts
- `benchmarks/results/full_1m_halfvec/benchmark_summary.csv` & `.json` (1M `halfvec(384)`)
- `benchmarks/results/benchmark_summary.csv` & `.json` (100k HNSW)
- `benchmarks/results/mid_ivfflat/benchmark_summary.csv` & `.json` (100k IVFFlat)
- `benchmarks/results/p95_p99_latency_by_strategy.png`
- `benchmarks/results/recall_vs_latency_tradeoff.png`
- `benchmarks/results/selectivity_prefilter_vs_postfilter.png`
