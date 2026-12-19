.PHONY: up down download-real embed-dev embed-mid load index-hnsw index-ivfflat bench plot test

DSN ?= postgresql://postgres:postgres@localhost:5433/hybrid_retrieval

up:
    docker compose up -d --build

down:
    docker compose down

download-real:
    python -m src.ingestion.download_real_corpus --tier dev --output data/real_dev

embed-dev:
    python -m src.ingestion.embed_real_corpus --data-dir data/real_dev

embed-mid:
    python -m src.ingestion.download_real_corpus --tier mid --output data/real_mid
    python -m src.ingestion.embed_real_corpus --data-dir data/real_mid

load:
    python -m src.ingestion.bulk_load --input data/real_dev --dsn $(DSN)

index-hnsw:
    docker exec -i hybrid_pgvector psql -U postgres -d hybrid_retrieval < sql/02_indexes_hnsw.sql

index-ivfflat:
    docker exec -i hybrid_pgvector psql -U postgres -d hybrid_retrieval < sql/03_indexes_ivfflat.sql

bench:
    python -m benchmarks.run_benchmarks --data-dir data/real_dev --output-dir benchmarks/results --dsn $(DSN)

plot:
    python -m benchmarks.plot_results --input-dir benchmarks/results --output-dir benchmarks/results

test:
    python -m pytest -v
