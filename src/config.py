"""Application configuration using Pydantic Settings."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env file."""

    database_url: str = "postgresql://postgres:postgres@localhost:5432/hybrid_retrieval"
    embedding_dim: int = 384
    default_rrf_k: int = 60
    default_oversample_factor: int = 10
    db_pool_min_size: int = 2
    db_pool_max_size: int = 16
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
