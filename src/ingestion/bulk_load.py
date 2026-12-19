"""High-speed PostgreSQL COPY bulk loader supporting document_chunks and document_chunks_1m (halfvec)."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from src.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _format_vector(vec: np.ndarray, halfvec: bool = False) -> str:
    fmt = ".4f" if halfvec else ".6f"
    return "[" + ",".join(f"{float(x):{fmt}}" for x in vec) + "]"


def bulk_load(
    data_dir: Path,
    dsn: str,
    table: str = "document_chunks",
    halfvec: bool = False,
    truncate: bool = True,
    batch_size: int = 20_000,
) -> None:
    parquet_path = data_dir / "chunks_meta.parquet"
    chunks_df = pd.read_parquet(parquet_path) if parquet_path.exists() else pd.read_csv(data_dir / "chunks_meta.csv")
    embeddings = np.load(data_dir / "embeddings.npy")

    t0 = time.perf_counter()
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            if table == "document_chunks":
                if truncate:
                    logger.info("Truncating existing tables...")
                    cur.execute("TRUNCATE document_chunks, documents, tenants RESTART IDENTITY CASCADE;")
                tenants_df = pd.read_csv(data_dir / "tenants.csv")
                with cur.copy("COPY tenants (tenant_id, org_name, tier, region) FROM STDIN") as copy:
                    for row in tenants_df.itertuples(index=False):
                        copy.write_row((int(row.tenant_id), str(row.org_name), str(row.tier), str(row.region)))
                docs_df = chunks_df.drop_duplicates(subset=["doc_id"]).copy()
                with cur.copy("COPY documents (doc_id, tenant_id, department, doc_type, access_level, academic_year, title) FROM STDIN") as copy:
                    for row in docs_df.itertuples(index=False):
                        copy.write_row((int(row.doc_id), int(row.tenant_id), str(row.department), str(row.doc_type), str(row.access_level), int(row.academic_year), f"{row.department} {row.doc_type} {row.academic_year} #{row.doc_id}"))
                cur.execute("SELECT setval(pg_get_serial_sequence('documents', 'doc_id'), COALESCE(MAX(doc_id), 1)) FROM documents;")
            elif truncate:
                logger.info("Truncating %s...", table)
                cur.execute(f"TRUNCATE {table} RESTART IDENTITY;")

            total = len(chunks_df)
            logger.info("Loading %d rows into %s (halfvec=%s) in batches of %d...", total, table, halfvec, batch_size)
            for start in range(0, total, batch_size):
                end = min(start + batch_size, total)
                with cur.copy(
                    f"COPY {table} (doc_id, tenant_id, department, doc_type, access_level, academic_year, content, embedding) FROM STDIN"
                ) as copy:
                    for idx in range(start, end):
                        row = chunks_df.iloc[idx]
                        copy.write_row(
                            (
                                int(row["doc_id"]),
                                int(row["tenant_id"]),
                                str(row["department"]),
                                str(row["doc_type"]),
                                str(row["access_level"]),
                                int(row["academic_year"]),
                                str(row["content"]),
                                _format_vector(embeddings[idx], halfvec=halfvec),
                            )
                        )
                elapsed_so_far = time.perf_counter() - t0
                logger.info("Loaded %d / %d rows (%.0f rows/sec)", end, total, end / max(elapsed_so_far, 1e-6))

            cur.execute(f"ANALYZE {table};")
        conn.commit()

    elapsed = time.perf_counter() - t0
    logger.info("Bulk load into %s finished in %.2fs (%.0f rows/sec).", table, elapsed, len(chunks_df) / elapsed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk load dataset into PostgreSQL via COPY.")
    parser.add_argument("--input", type=Path, default=Path("data/real_full"))
    parser.add_argument("--dsn", type=str, default=settings.database_url)
    parser.add_argument("--table", type=str, default="document_chunks")
    parser.add_argument("--halfvec", action="store_true")
    parser.add_argument("--no-truncate", action="store_true")
    parser.add_argument("--batch-size", type=int, default=20_000)
    args = parser.parse_args()

    bulk_load(args.input, args.dsn, table=args.table, halfvec=args.halfvec, truncate=not args.no_truncate, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
