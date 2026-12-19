"""Stream real public Wikipedia text from Hugging Face and map into multi-tenant institutional chunks."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import pandas as pd
from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

TIERS = {
    "dev": 10_000,
    "mid": 100_000,
    "full": 1_000_000,
}

DEPARTMENTS = ["CS", "EE", "ME", "Admin", "Finance", "Legal", "Library", "HR"]
DOC_TYPES = ["policy", "syllabus", "research_paper", "circular", "handbook", "minutes", "tender"]
ACCESS_LEVELS = ["public", "internal", "faculty", "restricted"]
ACADEMIC_YEARS = [2020, 2021, 2022, 2023, 2024, 2025, 2026]
TIERS_LIST = ["enterprise", "standard", "starter"]
REGIONS = ["ap-south-1", "us-east-1", "eu-west-1"]


def _det_int(key: str, mod: int) -> int:
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % mod


def _chunk_text(text: str, words_per_chunk: int = 180, overlap: int = 30) -> list[str]:
    words = text.split()
    if len(words) < 40:
        return []
    chunks = []
    step = max(words_per_chunk - overlap, 1)
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + words_per_chunk]).strip()
        if len(piece.split()) >= 35:
            chunks.append(piece)
        if start + words_per_chunk >= len(words):
            break
    return chunks


def download_and_chunk(tier: str, output_dir: Path, num_tenants: int = 50, num_eval_queries: int = 100) -> None:
    if tier not in TIERS:
        raise ValueError(f"Unknown tier '{tier}'. Choose from {list(TIERS.keys())}.")

    target_chunks = TIERS[tier]
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save deterministic tenants table
    tenants = [
        {
            "tenant_id": tid,
            "org_name": f"Institution_{tid:02d}_Portal",
            "tier": TIERS_LIST[_det_int(f"t_tier_{tid}", len(TIERS_LIST))],
            "region": REGIONS[_det_int(f"t_reg_{tid}", len(REGIONS))],
        }
        for tid in range(1, num_tenants + 1)
    ]
    pd.DataFrame(tenants).to_csv(output_dir / "tenants.csv", index=False)

    logger.info("Streaming wikimedia/wikipedia (20231101.en) for tier='%s' (%d real chunks)...", tier, target_chunks)
    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)

    rows = []
    eval_queries = []
    doc_id = 0

    for article in ds:
        title = str(article.get("title", "")).strip()
        text = str(article.get("text", "")).strip()
        if not title or not text:
            continue

        passages = _chunk_text(text, words_per_chunk=180, overlap=30)
        if not passages:
            continue

        doc_id += 1
        tenant_id = _det_int(f"tenant_{title}", num_tenants) + 1
        department = DEPARTMENTS[_det_int(f"dept_{title}", len(DEPARTMENTS))]
        doc_type = DOC_TYPES[_det_int(f"type_{title}", len(DOC_TYPES))]
        access_level = ACCESS_LEVELS[_det_int(f"acc_{title}", len(ACCESS_LEVELS))]
        academic_year = ACADEMIC_YEARS[_det_int(f"yr_{title}", len(ACADEMIC_YEARS))]

        for p_idx, content in enumerate(passages):
            rows.append(
                {
                    "doc_id": doc_id,
                    "tenant_id": tenant_id,
                    "department": department,
                    "doc_type": doc_type,
                    "access_level": access_level,
                    "academic_year": academic_year,
                    "content": content,
                }
            )
            # Capture real article title + snippet as eval queries
            if p_idx == 0 and len(eval_queries) < num_eval_queries:
                eval_queries.append(
                    {
                        "query_id": len(eval_queries),
                        "tenant_id": tenant_id,
                        "department": department,
                        "doc_type": doc_type,
                        "academic_year": academic_year,
                        "query_text": f"{title} { ' '.join(content.split()[:12]) }",
                    }
                )
            if len(rows) >= target_chunks:
                break

        if doc_id % 500 == 0:
            logger.info("Collected %d / %d real chunks across %d documents...", len(rows), target_chunks, doc_id)

        if len(rows) >= target_chunks:
            break

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "chunks_meta.csv", index=False)
    df.to_parquet(output_dir / "chunks_meta.parquet", index=False)

    with open(output_dir / "eval_queries.json", "w", encoding="utf-8") as f:
        json.dump(eval_queries, f, indent=2)

    logger.info("Saved %d real chunks to %s", len(df), output_dir.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real public corpus and chunk into multi-tenant schema.")
    parser.add_argument("--tier", choices=list(TIERS.keys()), default="dev")
    parser.add_argument("--output", type=Path, default=Path("data/real_dev"))
    parser.add_argument("--tenants", type=int, default=50)
    parser.add_argument("--queries", type=int, default=100)
    args = parser.parse_args()
    download_and_chunk(args.tier, args.output, num_tenants=args.tenants, num_eval_queries=args.queries)


if __name__ == "__main__":
    main()
