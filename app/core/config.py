from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://card:card@localhost:5432/card"
    db_pool_min_size: int = 1
    db_pool_max_size: int = 10
    db_connection_timeout: float = 2.0
    llm_base_url: str = "http://localhost:1234/v1"
    llm_api_key: str = "lm-studio"
    llm_model: str = "local-model"
    llm_input_price_per_million: Decimal = Decimal(0)
    llm_output_price_per_million: Decimal = Decimal(0)
    llm_utility_model: str = "local-model"
    llm_utility_input_price_per_million: Decimal = Decimal(0)
    llm_utility_output_price_per_million: Decimal = Decimal(0)
    llm_timeout_seconds: float = 120.0
    llm_max_attempts: int = 3
    llm_strict_schema: bool = True
    llm_retry_initial_delay_seconds: float = 0.5
    llm_retry_max_delay_seconds: float = 4.0
    card_confidence_threshold: float = Field(default=0.7, ge=0, le=1)
    confidence_human_threshold: float = Field(default=0.5, ge=0, le=1)
    card_title_max_len: int = Field(default=60, gt=0)
    max_fix_attempts: int = Field(default=2, ge=0)
    max_pipeline_rounds: int = Field(default=3, gt=0)
    suspicious_chunk_limit: int = Field(default=2, ge=0)
    source_coverage_threshold: float = Field(default=0.8, ge=0, le=1)
    temporal_address: str = "localhost:7233"
    temporal_namespace: str = "default"
    temporal_task_queue: str = "product-card-generator"
    document_upload_dir: Path = Path("data/uploads")
    document_max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    document_chunk_size: int = Field(default=1200, gt=0)
    document_chunk_overlap: int = Field(default=200, ge=0)
    embedding_model: str = "google/embeddinggemma-300m"
    embedding_dimension: int = Field(default=768, gt=0)
    embedding_batch_size: int = Field(default=32, gt=0)
    embedding_device: Literal["auto", "cpu", "cuda"] = "auto"
    search_vector_threshold: float = Field(default=0.40, ge=-1, le=1)
    search_fulltext_threshold: float = Field(default=0.01, ge=0)
    search_hybrid_threshold: float = Field(default=0.016, ge=0)
    retrieval_top_k: int = Field(default=5, gt=0)
    retrieval_threshold: float = Field(default=0.35, ge=-1, le=1)
    generation_context_max_chars: int = Field(default=12_000, gt=0)
    generation_search_limit: int = Field(default=20, ge=1, le=50)
    security_injection_threshold: float = Field(default=0.5, gt=0, le=1)

    @property
    def temporal_host(self) -> str:
        return self.temporal_address

    @property
    def embed_dim(self) -> int:
        return self.embedding_dimension

    @property
    def context_char_limit(self) -> int:
        return self.generation_context_max_chars

    @property
    def llm_max_retries(self) -> int:
        return self.llm_max_attempts

    @property
    def llm_timeout_s(self) -> float:
        return self.llm_timeout_seconds

    @property
    def llm_model_cheap(self) -> str:
        return self.llm_utility_model


settings = Settings()
