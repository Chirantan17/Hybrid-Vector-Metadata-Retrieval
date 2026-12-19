"""1M-scale halfvec(384) benchmark suite against document_chunks_1m."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

import asyncpg
import numpy as np
import pandas as pd

from src.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _vec_literal(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{float(x):.4f}" for x in vec) + "]"


def _where_clause(q: dict[str, Any], bucket: str) -> tuple[str, list[Any]]:
    if bucket == "high_0.5pct":
        return "tenant_id = $2 AND doc_type = $3 AND academic_year = $4", [q["tenant_id"], q["doc_type"], q["academic_year"]]
    if bucket == "medium_5pct":
        return "tenant_id = $2 AND department = $3", [q["tenant_id"], q["department"]]
    return "tenant_id = $2", [q["tenant_id"]]


def _compute_metrics(latencies_ms: list[float], elapsed_s: float) -> dict[str, float]:
    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "qps": round(len(latencies_ms) / max(elapsed_s, 1e-6), 2),
    }


def _recall_at_k(retrieved: list[int], gt: set[int], k: int = 10) -> float:
    return len(set(retrieved[:k]) & gt) / min(len(gt), k) if gt else 0.0


async def run_1m_suite(data_dir: Path, output_dir: Path, dsn: str, table: str = "document_chunks_1m", num_queries: int = 50) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "eval_queries.json", "r", encoding="utf-8") as f:
        eval_meta = json.load(f)[:num_queries]
    eval_embeddings = np.load(data_dir / "eval_embeddings.npy")[:num_queries]

    pool = await asyncpg.create_pool(dsn=dsn, min_size=2, max_size=8)
    results: list[dict[str, Any]] = []

    try:
        buckets = ["high_0.5pct", "medium_5pct", "broad_tenant"]
        gt_cache: dict[tuple[int, str], set[int]] = {}

        logger.info("Computing exact ground truth on %s (%d queries x %d buckets)...", table, len(eval_meta), len(buckets))
        async with pool.acquire() as conn:
            for bucket in buckets:
                for i, q in enumerate(eval_meta):
                    where_sql, params = _where_clause(q, bucket)
                    sql = f"""
                        SELECT chunk_id
                        FROM {table}
                        WHERE {where_sql}
                        ORDER BY embedding <=> $1::halfvec(384)
                        LIMIT 10;
                    """
                    async with conn.transaction():
                        await conn.execute("SET LOCAL enable_indexscan = off;")
                        await conn.execute("SET LOCAL enable_bitmapscan = off;")
                        rows = await conn.fetch(sql, _vec_literal(eval_embeddings[i]), *params)
                    gt_cache[(i, bucket)] = {r["chunk_id"] for r in rows}

        configs = [
            {"strategy": "dense_pre_ef40", "mode": "pre", "ef_search": 40},
            {"strategy": "dense_pre_ef100", "mode": "pre", "ef_search": 100},
            {"strategy": "dense_pre_ef200", "mode": "pre", "ef_search": 200},
            {"strategy": "dense_post_x10", "mode": "post", "ef_search": 100},
            {"strategy": "sparse_gin", "mode": "sparse"},
            {"strategy": "hybrid_rrf", "mode": "hybrid", "ef_search": 100},
        ]

        for bucket in buckets:
            for cfg in configs:
                latencies: list[float] = []
                recalls: list[float] = []
                zero_hits = 0
                t_start = time.perf_counter()

                async with pool.acquire() as conn:
                    for i, q in enumerate(eval_meta):
                        where_sql, params = _where_clause(q, bucket)
                        vec_str = _vec_literal(eval_embeddings[i])

                        async with conn.transaction():
                            t0 = time.perf_counter()
                            if cfg["mode"] == "pre":
                                await conn.execute(f"SET LOCAL hnsw.ef_search = {cfg['ef_search']};")
                                rows = await conn.fetch(
                                    f"SELECT chunk_id FROM {table} WHERE {where_sql} ORDER BY embedding <=> $1::halfvec(384) LIMIT 10;",
                                    vec_str,
                                    *params,
                                )
                                ids = [r["chunk_id"] for r in rows]
                            elif cfg["mode"] == "post":
                                await conn.execute(f"SET LOCAL hnsw.ef_search = {cfg['ef_search']};")
                                rows = await conn.fetch(
                                    f"""
                                    WITH candidates AS (
                                        SELECT chunk_id, tenant_id, department, doc_type, academic_year
                                        FROM {table}
                                        ORDER BY embedding <=> $1::halfvec(384)
                                        LIMIT 100
                                    )
                                    SELECT chunk_id FROM candidates WHERE {where_sql} LIMIT 10;
                                    """,
                                    vec_str,
                                    *params,
                                )
                                ids = [r["chunk_id"] for r in rows]
                            elif cfg["mode"] == "sparse":
                                rows = await conn.fetch(
                                    f"SELECT chunk_id FROM {table} WHERE {where_sql} AND tsv @@ plainto_tsquery('english', $1) ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', $1)) DESC LIMIT 10;",
                                    q["query_text"],
                                    *params,
                                )
                                ids = [r["chunk_id"] for r in rows]
                            else:
                                await conn.execute(f"SET LOCAL hnsw.ef_search = {cfg['ef_search']};")
                                d_rows = await conn.fetch(
                                    f"SELECT chunk_id FROM {table} WHERE {where_sql} ORDER BY embedding <=> $1::halfvec(384) LIMIT 50;",
                                    vec_str,
                                    *params,
                                )
                                s_rows = await conn.fetch(
                                    f"SELECT chunk_id FROM {table} WHERE {where_sql} AND tsv @@ plainto_tsquery('english', $1) ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', $1)) DESC LIMIT 50;",
                                    q["query_text"],
                                    *params,
                                )
                                scores: dict[int, float] = {}
                                for r_idx, r in enumerate(d_rows, 1):
                                    scores[r["chunk_id"]] = scores.get(r["chunk_id"], 0.0) + 1.0 / (60 + r_idx)
                                for r_idx, r in enumerate(s_rows, 1):
                                    scores[r["chunk_id"]] = scores.get(r["chunk_id"], 0.0) + 1.0 / (60 + r_idx)
                                ids = [cid for cid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:10]]

                            ms = (time.perf_counter() - t0) * 1000.0

                        latencies.append(ms)
                        if not ids:
                            zero_hits += 1
                        recalls.append(_recall_at_k(ids, gt_cache[(i, bucket)], k=10))

                elapsed_s = time.perf_counter() - t_start
                row = {
                    "bucket": bucket,
                    "strategy": cfg["strategy"],
                    "queries": len(eval_meta),
                    "recall_at_10": round(float(np.mean(recalls)), 4),
                    "zero_result_rate": round(zero_hits / len(eval_meta), 4),
                    **_compute_metrics(latencies, elapsed_s),
                }
                results.append(row)
                logger.info("[%s] %-16s | p50=%.2fms p95=%.2fms p99=%.2fms | R@10=%.3f | zero=%.1f%%", bucket, cfg["strategy"], row["p50_ms"], row["p95_ms"], row["p99_ms"], row["recall_at_10"], row["zero_result_rate"] * 100)

        pd.DataFrame(results).to_csv(output_dir / "benchmark_summary.csv", index=False)
        with open(output_dir / "benchmark_summary.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        logger.info("Saved 1M halfvec benchmarks to %s", output_dir.resolve())
    finally:
        await pool.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 1M halfvec(384) benchmark suite.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/real_full"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/full_1m_halfvec"))
    parser.add_argument("--dsn", type=str, default=settings.database_url)
    parser.add_argument("--queries", type=int, default=50)
    args = parser.parse_args()
    asyncio.run(run_1m_suite(args.data_dir, args.output_dir, args.dsn, num_queries=args.queries))


if __name__ == "__main__":
    main()
