"""Generate latency, recall tradeoff, and selectivity comparison PNG plots."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_all(input_dir: Path, output_dir: Path) -> None:
    csv_path = input_dir / "benchmark_summary.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Benchmark CSV not found at {csv_path}. Run run_benchmarks.py first.")

    df = pd.read_csv(csv_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("ggplot")

    sub = df[df["bucket"] == "medium_5pct"].copy()
    if not sub.empty:
        x = np.arange(len(sub))
        w = 0.35
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - w / 2, sub["p95_ms"], width=w, label="p95 Latency (ms)", color="#2563eb")
        ax.bar(x + w / 2, sub["p99_ms"], width=w, label="p99 Latency (ms)", color="#dc2626")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["strategy"], rotation=20, ha="right")
        ax.set_ylabel("Latency (ms)")
        ax.set_title("p95 / p99 Query Latency by Strategy (Medium Selectivity ~5%)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "p95_p99_latency_by_strategy.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for strategy, grp in df.groupby("strategy"):
        ax.scatter(grp["p95_ms"], grp["recall_at_10"], s=90, label=strategy, alpha=0.85)
    ax.set_xlabel("p95 Latency (ms)")
    ax.set_ylabel("Recall@10")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Recall@10 vs. p95 Latency Tradeoff Across Selectivity Buckets")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(output_dir / "recall_vs_latency_tradeoff.png", dpi=150)
    plt.close(fig)

    pf = df[df["strategy"].isin(["dense_pre_ef100", "dense_post_x10"])].copy()
    if not pf.empty:
        buckets = ["high_0.5pct", "medium_5pct", "broad_tenant"]
        pre_vals = [pf[(pf["bucket"] == b) & (pf["strategy"] == "dense_pre_ef100")]["recall_at_10"].mean() for b in buckets]
        post_vals = [pf[(pf["bucket"] == b) & (pf["strategy"] == "dense_post_x10")]["recall_at_10"].mean() for b in buckets]

        x = np.arange(len(buckets))
        w = 0.35
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(x - w / 2, pre_vals, width=w, label="Pre-Filter (ef_search=100)", color="#16a34a")
        ax.bar(x + w / 2, post_vals, width=w, label="Post-Filter (10x oversample)", color="#ea580c")
        ax.set_xticks(x)
        ax.set_xticklabels(["High (~0.5%)", "Medium (~5%)", "Broad (Tenant-only)"])
        ax.set_ylabel("Recall@10")
        ax.set_ylim(0, 1.05)
        ax.set_title("Pre-Filtering vs. Post-Filtering Recall@10 by Selectivity")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "selectivity_prefilter_vs_postfilter.png", dpi=150)
        plt.close(fig)

    print(f"Generated plots in {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot benchmark CSV results.")
    parser.add_argument("--input-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()
    plot_all(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
