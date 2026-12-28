"""Configuration settings loaded from environment variables or .env files."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

EmbeddingProviderName = Literal["local-hash", "gemini", "openai-compat"]
GenerationProviderName = Literal["extractive", "gemini", "openai-compat"]


class Settings(BaseSettings):
    """Runtime configuration for ingestion, retrieval, generation, and API serving."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    rag_db_path: str = Field(default="data/rag_index.db")
    ingest_root: str | None = Field(default=None)
    max_content_chars: int = Field(default=200_000, ge=1000)

    embedding_provider: EmbeddingProviderName = Field(default="local-hash")
    embedding_dim: int = Field(default=384, ge=64, le=3072)

    generation_provider: GenerationProviderName = Field(default="extractive")

    rrf_k: int = Field(default=60, ge=1)
    dense_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    mmr_lambda: float = Field(default=0.75, ge=0.0, le=1.0)
    min_retrieval_score: float = Field(default=0.01, ge=0.0)
    min_grounding_ratio: float = Field(default=0.35, ge=0.0, le=1.0)

    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-helium")
    gemini_embedding_model: str = Field(default="gemini-embedding-001")

    openai_api_key: str | None = Field(default=None)
    openai_base_url: str = Field(default="http://localhost:11434/v1")
    openai_model: str = Field(default="llama3.2")
    openai_embedding_model: str = Field(default="nomic-embed-text")
