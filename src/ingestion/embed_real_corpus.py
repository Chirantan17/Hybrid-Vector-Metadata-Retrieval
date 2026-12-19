"""Encode real corpus chunks & eval queries with sentence-transformers/all-MiniLM-L6-v2 (384-D, L2-normalized).
Automatically enables CUDA + FP16 on GPUs with resumable disk checkpointing.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def encode_corpus(
    data_dir: Path,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 512,
    checkpoint_every: int = 25_000,
    fp16_disk: bool = False,
) -> None:
    parquet_path = data_dir / "chunks_meta.parquet"
    csv_path = data_dir / "chunks_meta.csv"
    df = pd.read_parquet(parquet_path) if parquet_path.exists() else pd.read_csv(csv_path)

    texts = df["content"].astype(str).tolist()
    total = len(texts)
    dtype = np.float16 if fp16_disk else np.float32

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    if use_cuda:
        logger.info("Loading %s on CUDA (%s, FP16) for %d chunks (batch_size=%d, disk=%s)...", model_name, torch.cuda.get_device_name(0), total, batch_size, dtype.__name__)
    else:
        logger.info("Loading %s on CPU (FP32) for %d chunks...", model_name, total)

    model = SentenceTransformer(model_name, device=device)
    if use_cuda:
        model.half()

    out_path = data_dir / "embeddings.npy"
    ckpt_path = data_dir / "embeddings_ckpt.npy"
    meta_ckpt = data_dir / "embeddings_ckpt.json"

    start_idx = 0
    embeddings = np.zeros((total, 384), dtype=dtype)

    if ckpt_path.exists() and meta_ckpt.exists():
        with open(meta_ckpt, "r", encoding="utf-8") as f:
            done = int(json.load(f).get("completed", 0))
        if 0 < done < total:
            saved = np.load(ckpt_path)
            embeddings[:done] = saved[:done].astype(dtype)
            start_idx = done
            logger.info("Resuming from checkpoint at chunk %d / %d", start_idx, total)

    t0 = time.perf_counter()
    for pos in range(start_idx, total, checkpoint_every):
        end = min(pos + checkpoint_every, total)
        with torch.inference_mode():
            batch_vecs = model.encode(
                texts[pos:end],
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(dtype)
        embeddings[pos:end] = batch_vecs

        np.save(ckpt_path, embeddings)
        with open(meta_ckpt, "w", encoding="utf-8") as f:
            json.dump({"completed": end, "total": total}, f)

        elapsed = time.perf_counter() - t0
        rate = (end - start_idx) / max(elapsed, 1e-6)
        eta_min = (total - end) / max(rate, 1e-6) / 60.0
        logger.info("Encoded %d / %d chunks (%.1f chunks/sec, ETA %.1f min)", end, total, rate, eta_min)

    np.save(out_path, embeddings)
    if ckpt_path.exists():
        ckpt_path.unlink()
    if meta_ckpt.exists():
        meta_ckpt.unlink()

    queries_path = data_dir / "eval_queries.json"
    if queries_path.exists():
        with open(queries_path, "r", encoding="utf-8") as f:
            q_meta = json.load(f)
        q_texts = [q["query_text"] for q in q_meta]
        with torch.inference_mode():
            q_vecs = model.encode(
                q_texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(dtype)
        np.save(data_dir / "eval_embeddings.npy", q_vecs)
        logger.info("Encoded %d eval queries -> eval_embeddings.npy", len(q_texts))

    logger.info("All real embeddings saved to %s in %.1fs", out_path.resolve(), time.perf_counter() - t0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed real corpus chunks with all-MiniLM-L6-v2.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/real_full"))
    parser.add_argument("--model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--checkpoint-every", type=int, default=25_000)
    parser.add_argument("--fp16-disk", action="store_true", help="Save embeddings as float16 .npy")
    args = parser.parse_args()
    encode_corpus(args.data_dir, model_name=args.model, batch_size=args.batch_size, checkpoint_every=args.checkpoint_every, fp16_disk=args.fp16_disk)


if __name__ == "__main__":
    main()
