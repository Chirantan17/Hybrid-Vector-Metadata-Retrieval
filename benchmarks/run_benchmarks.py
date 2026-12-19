"""Benchmark suite measuring p50/p95/p99 latency, QPS, Recall@10, and zero-result rate."""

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
from pgvector.asyncpg import register_vector

from src.config import settings
from src.models import MetadataFilter
from src.retrieval.dense import dense_search
from src.retrieval.hybrid import hybrid_search
from src.retrieval.sparse import sparse_search

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _compute_metrics(latencies_ms: list[float], elapsed_s: float) -> dict[str, float]:
    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "qps": round(len(latencies_ms) / max(elapsed_s, 1e-6), 2),
    }


def _recall_at_k(retrieved: list[int], ground_truth: set[int], k: int = 10) -> float:
    if not ground_truth:
        return 0.0
    return len(set(retrieved[:k]) & ground_truth) / min(len(ground_truth), k)


async def _get_exact_ground_truth(
    conn: asyncpg.Connection,
    query_vec: np.ndarray,
    filters: MetadataFilter,
    top_k: int = 10,
) -> set[int]:
    """Compute exact sequential-scan top-k chunk IDs for Recall@10."""
    await conn.execute("SET LOCAL enable_indexscan = off;")
    await conn.execute("SET LOCAL enable_bitmapscan = off;")
    hits, _ = await dense_search(conn, query_vec.tolist(), filters, top_k=top_k, filter_mode="pre")
    return {h.chunk_id for h in hits}


def _build_filter_for_bucket(q: dict[str, Any], bucket: str) -> MetadataFilter:
    if bucket == "high_0.5pct":
        return MetadataFilter(
            tenant_id=q["tenant_id"],
            doc_type=q["doc_type"],
            academic_year=q["academic_year"],
        )
    if bucket == "medium_5pct":
        return MetadataFilter(
            tenant_id=q["tenant_id"],
            department=q["department"],
        )
    return MetadataFilter(tenant_id=q["tenant_id"])


async def run_suite(data_dir: Path, output_dir: Path, dsn: str, num_queries: int = 50) -> None:
    """Run latency, recall, and selectivity sweeps and save CSV + JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "eval_queries.json", "r", encoding="utf-8") as f:
        eval_meta = json.load(f)[:num_queries]
    eval_embeddings = np.load(data_dir / "eval_embeddings.npy")[:num_queries]

    pool = await asyncpg.create_pool(dsn=dsn, min_size=2, max_size=16, init=register_vector)
    results: list[dict[str, Any]] = []

    try:
        buckets = ["high_0.5pct", "medium_5pct", "broad_tenant"]
        gt_cache: dict[tuple[int, str], set[int]] = {}

        logger.info("Computing exact ground truth for %d queries x %d buckets...", len(eval_meta), len(buckets))
        async with pool.acquire() as conn:
            for bucket in buckets:
                for i, q in enumerate(eval_meta):
                    flt = _build_filter_for_bucket(q, bucket)
                    async with conn.transaction():
                        gt_cache[(i, bucket)] = await _get_exact_ground_truth(conn, eval_embeddings[i], flt, top_k=10)

        configs = [
            {"strategy": "dense_pre_ef40", "mode": "dense", "filter_mode": "pre", "ef_search": 40},
            {"strategy": "dense_pre_ef100", "mode": "dense", "filter_mode": "pre", "ef_search": 100},
            {"strategy": "dense_pre_ef200", "mode": "dense", "filter_mode": "pre", "ef_search": 200},
            {"strategy": "dense_post_x10", "mode": "dense", "filter_mode": "post", "ef_search": 100, "oversample": 10},
            {"strategy": "sparse_gin", "mode": "sparse", "filter_mode": "pre"},
            {"strategy": "hybrid_rrf", "mode": "hybrid", "filter_mode": "pre", "ef_search": 100},
        ]

        for bucket in buckets:
            for cfg in configs:
                latencies: list[float] = []
                recalls: list[float] = []
                zero_hits = 0

                t_start = time.perf_counter()
                async with pool.acquire() as conn:
                    for i, q in enumerate(eval_meta):
                        flt = _build_filter_for_bucket(q, bucket)
                        vec_list = eval_embeddings[i].tolist()

                        async with conn.transaction():
                            if cfg["mode"] == "dense":
                                hits, ms = await dense_search(
                                    conn,
                                    vec_list,
                                    flt,
                                    top_k=10,
                                    filter_mode=cfg["filter_mode"],
                                    oversample_factor=cfg.get("oversample", 10),
                                    ef_search=cfg.get("ef_search"),
                                )
                            elif cfg["mode"] == "sparse":
                                hits, ms = await sparse_search(conn, q["query_text"], flt, top_k=10)
                            else:
                                hits, timings = await hybrid_search(
                                    conn,
                                    q["query_text"],
                                    vec_list,
                                    flt,
                                    top_k=10,
                                    ef_search=cfg.get("ef_search"),
                                )
                                ms = timings["total_ms"]

                        latencies.append(ms)
                        if len(hits) == 0:
                            zero_hits += 1
                        recalls.append(_recall_at_k([h.chunk_id for h in hits], gt_cache[(i, bucket)], k=10))

                elapsed_s = time.perf_counter() - t_start
                metrics = _compute_metrics(latencies, elapsed_s)
                row = {
                    "bucket": bucket,
                    "strategy": cfg["strategy"],
                    "filter_mode": cfg["filter_mode"],
                    "queries": len(eval_meta),
                    "recall_at_10": round(float(np.mean(recalls)), 4),
                    "zero_result_rate": round(zero_hits / len(eval_meta), 4),
                    **metrics,
                }
                results.append(row)
                logger.info(
                    "[%s] %-16s | p50=%.2fms p95=%.2fms p99=%.2fms | R@10=%.3f | zero=%.1f%%",
                    bucket,
                    cfg["strategy"],
                    row["p50_ms"],
                    row["p95_ms"],
                    row["p99_ms"],
                    row["recall_at_10"],
                    row["zero_result_rate"] * 100,
                )

        df = pd.DataFrame(results)
        csv_path = output_dir / "benchmark_summary.csv"
        json_path = output_dir / "benchmark_summary.json"
        df.to_csv(csv_path, index=False)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        logger.info("Saved benchmark results to %s and %s", csv_path, json_path)
    finally:
        await pool.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hybrid vector & metadata retrieval benchmarks.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/dev"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--dsn", type=str, default=settings.database_url)
    parser.add_argument("--queries", type=int, default=50)
    args = parser.parse_args()

    asyncio.run(run_suite(args.data_dir, args.output_dir, args.dsn, num_queries=args.queries))


if __name__ == "__main__":
    main()
