"""Generate realistic multi-tenant institutional datasets (dev=10k, mid=100k, full=1M)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SCALE_TIERS = {
    "dev": 10_000,
    "mid": 100_000,
    "full": 1_000_000,
}

DEPARTMENTS = ["CS", "EE", "ME", "Admin", "Finance", "Legal", "Library", "HR"]
DOC_TYPES = ["policy", "syllabus", "research_paper", "circular", "handbook", "minutes", "tender"]
ACCESS_LEVELS = ["public", "internal", "faculty", "restricted"]
ACCESS_WEIGHTS = [0.30, 0.35, 0.25, 0.10]
ACADEMIC_YEARS = [2020, 2021, 2022, 2023, 2024, 2025, 2026]
TIERS = ["enterprise", "standard", "starter"]
REGIONS = ["ap-south-1", "us-east-1", "eu-west-1"]

DOMAIN_VOCAB = {
    "CS": [
        "distributed consensus", "pgvector indexing", "CUDA kernel optimization",
        "operating systems syllabus", "cryptography audit", "machine learning lab",
    ],
    "EE": [
        "signal processing", "VLSI tapeout", "power grid stability",
        "embedded firmware", "antenna array calibration", "sensor telemetry",
    ],
    "ME": [
        "thermodynamics curriculum", "finite element analysis", "CAD tolerance",
        "robotics actuator", "fluid dynamics bench", "manufacturing SOP",
    ],
    "Admin": [
        "hostel allotment circular", "academic calendar", "examination schedule",
        "committee minutes", "campus access policy", "accreditation compliance",
    ],
    "Finance": [
        "quarterly budget variance", "research grant audit", "procurement tender",
        "stipend disbursement", "GST invoice policy", "capital expenditure",
    ],
    "Legal": [
        "non-disclosure agreement", "data retention clause", "multi-tenant isolation",
        "GDPR compliance", "patent filing handbook", "vendor liability",
    ],
    "Library": [
        "IEEE digital archive", "interlibrary loan", "thesis repository",
        "citation guideline", "open access policy", "journal subscription",
    ],
    "HR": [
        "faculty recruitment", "onboarding checklist", "leave accrual policy",
        "performance appraisal", "code of conduct", "benefits handbook",
    ],
}

TEMPLATES = [
    "Institutional {doc_type} (REF-{year}-{ref_id}) for the {dept} department covering {t1} and {t2}.",
    "Official {dept} {doc_type} issued in {year}: updated procedures regarding {t1}, with mandatory review of {t2}.",
    "Summary of {dept} {doc_type} guidelines for {year}. Key topics include {t1} and cross-tenant {t2}.",
]


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


def generate_tenants(num_tenants: int = 50, seed: int = 42) -> pd.DataFrame:
    """Create 50 simulated institutional tenants."""
    rng = np.random.default_rng(seed)
    rows = []
    for tid in range(1, num_tenants + 1):
        rows.append(
            {
                "tenant_id": tid,
                "org_name": f"Institution_{tid:02d}_Portal",
                "tier": str(rng.choice(TIERS, p=[0.2, 0.5, 0.3])),
                "region": str(rng.choice(REGIONS)),
            }
        )
    return pd.DataFrame(rows)


def generate_synthetic_embeddings(
    num_chunks: int,
    dept_indices: np.ndarray,
    dim: int = 384,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate clustered L2-normalized vectors for realistic semantic structure."""
    rng = np.random.default_rng(seed)
    num_clusters = len(DEPARTMENTS)
    centroids = _l2_normalize(rng.standard_normal((num_clusters, dim)).astype(np.float32))

    # Add controlled Gaussian jitter around department centroid
    noise = rng.normal(loc=0.0, scale=0.35, size=(num_chunks, dim)).astype(np.float32)
    embeddings = _l2_normalize(centroids[dept_indices] + noise)
    return embeddings, centroids


def generate_dataset(
    scale: str,
    output_dir: Path,
    dim: int = 384,
    num_tenants: int = 50,
    num_eval_queries: int = 200,
    seed: int = 42,
) -> None:
    """Generate tenants, documents/chunks metadata, embeddings, and eval queries."""
    if scale not in SCALE_TIERS:
        raise ValueError(f"Unknown scale '{scale}'. Choose from {list(SCALE_TIERS.keys())}.")

    num_chunks = SCALE_TIERS[scale]
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    logger.info("Generating scale='%s' (%d chunks, %d tenants, dim=%d)...", scale, num_chunks, num_tenants, dim)

    tenants_df = generate_tenants(num_tenants=num_tenants, seed=seed)
    tenants_df.to_csv(output_dir / "tenants.csv", index=False)

    # Skewed tenant distribution (mirrors real enterprise multi-tenant traffic)
    tenant_probs = np.linspace(3.0, 0.5, num_tenants)
    tenant_probs /= tenant_probs.sum()
    tenant_ids = rng.choice(np.arange(1, num_tenants + 1), size=num_chunks, p=tenant_probs)

    dept_indices = rng.integers(0, len(DEPARTMENTS), size=num_chunks)
    doc_type_indices = rng.integers(0, len(DOC_TYPES), size=num_chunks)
    access_indices = rng.choice(len(ACCESS_LEVELS), size=num_chunks, p=ACCESS_WEIGHTS)
    years = rng.choice(ACADEMIC_YEARS, size=num_chunks)

    # Build readable institutional prose for sparse tsvector hits
    contents = []
    for i in range(num_chunks):
        dept = DEPARTMENTS[dept_indices[i]]
        doc_type = DOC_TYPES[doc_type_indices[i]]
        vocab = DOMAIN_VOCAB[dept]
        t1 = vocab[i % len(vocab)]
        t2 = vocab[(i + 2) % len(vocab)]
        tpl = TEMPLATES[i % len(TEMPLATES)]
        contents.append(
            tpl.format(doc_type=doc_type, year=int(years[i]), ref_id=i % 10000, dept=dept, t1=t1, t2=t2)
        )

    chunks_df = pd.DataFrame(
        {
            "doc_id": (np.arange(num_chunks) // 2) + 1,
            "tenant_id": tenant_ids,
            "department": [DEPARTMENTS[idx] for idx in dept_indices],
            "doc_type": [DOC_TYPES[idx] for idx in doc_type_indices],
            "access_level": [ACCESS_LEVELS[idx] for idx in access_indices],
            "academic_year": years,
            "content": contents,
        }
    )
    chunks_df.to_csv(output_dir / "chunks_meta.csv", index=False)

    embeddings, centroids = generate_synthetic_embeddings(num_chunks, dept_indices, dim=dim, seed=seed)
    np.save(output_dir / "embeddings.npy", embeddings)

    # Generate evaluation query set for reproducible Recall@10 and latency sweeps
    q_dept_idx = rng.integers(0, len(DEPARTMENTS), size=num_eval_queries)
    q_noise = rng.normal(loc=0.0, scale=0.35, size=(num_eval_queries, dim)).astype(np.float32)
    q_embeddings = _l2_normalize(centroids[q_dept_idx] + q_noise)
    np.save(output_dir / "eval_embeddings.npy", q_embeddings)

    eval_meta = []
    for i in range(num_eval_queries):
        dept = DEPARTMENTS[q_dept_idx[i]]
        vocab = DOMAIN_VOCAB[dept]
        eval_meta.append(
            {
                "query_id": i,
                "tenant_id": int(rng.choice(np.arange(1, 11))),
                "department": dept,
                "doc_type": DOC_TYPES[i % len(DOC_TYPES)],
                "academic_year": ACADEMIC_YEARS[i % len(ACADEMIC_YEARS)],
                "query_text": f"{dept} {vocab[i % len(vocab)]}",
            }
        )
    with open(output_dir / "eval_queries.json", "w", encoding="utf-8") as f:
        json.dump(eval_meta, f, indent=2)

    logger.info("Dataset saved to %s", output_dir.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate multi-tenant retrieval dataset.")
    parser.add_argument("--scale", choices=list(SCALE_TIERS.keys()), default="dev")
    parser.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument("--output", type=Path, default=Path("data/dev"))
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--queries", type=int, default=200)
    args = parser.parse_args()

    if args.mode == "real":
        logger.warning("Real mode requires sentence-transformers; falling back to synthetic for reproducibility.")

    generate_dataset(
        scale=args.scale,
        output_dir=args.output,
        dim=args.dim,
        num_eval_queries=args.queries,
    )


if __name__ == "__main__":
    main()
