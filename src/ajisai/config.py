"""Runtime configuration for Ajisai Core."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ajisai.locales import DEFAULT_LOCALE, Locale


class Settings(BaseSettings):
    """Application settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="AJISAI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    locale: Locale = DEFAULT_LOCALE

    # --- LLM configuration ---
    llm_provider: Literal["openai", "local"] = "openai"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.2
    llm_timeout_seconds: float = 90.0

    # Local OpenAI-compatible inference endpoint (e.g. Ollama / vLLM / llama.cpp)
    local_llm_base_url: str = "http://127.0.0.1:11434/v1"
    local_llm_model: str = "qwen2.5:14b"
    local_llm_api_key: str = "local"

    # --- Embedding configuration ---
    embedding_provider: Literal["openai", "local"] = "openai"
    embedding_model: str = "text-embedding-3-small"
    local_embedding_model: str = "BAAI/bge-m3"

    # --- PowerContext (independent server process) ---
    powercontext_base_url: str = "http://127.0.0.1:8000"
    powercontext_auth_token: str | None = None
    powercontext_timeout_seconds: float = 20.0
    powercontext_fail_open: bool = True
    powercontext_scope_prefix: str = "ajisai:project"

    # --- Academic data sources ---
    openalex_mailto: str = ""
    openalex_api_key: str = ""
    semantic_scholar_api_key: str = ""
    search_timeout_seconds: float = 20.0
    arxiv_timeout_seconds: float = 12.0

    # --- Agent execution limits ---
    agent_engine: Literal["legacy", "harness"] = "legacy"
    max_model_steps: int = Field(default=10, ge=1, le=30)
    max_verify_rounds: int = Field(default=2, ge=0, le=6)
    max_replan_rounds: int = Field(default=3, ge=0, le=10)
    max_tool_calls_per_run: int = Field(default=24, ge=1, le=100)
    max_papers_per_search: int = Field(default=8, ge=1, le=30)
    max_papers_to_ingest: int = Field(default=5, ge=1, le=20)
    prepared_context_max_bytes: int = Field(default=12000, ge=1000, le=64000)

    # --- Local storage & HTTP server ---
    data_dir: Path = Path(".ajisai")
    server_host: str = "127.0.0.1"
    server_port: int = 8100

    @property
    def db_path(self) -> Path:
        return self.data_dir / "ajisai.db"

    @property
    def papers_dir(self) -> Path:
        return self.data_dir / "papers"

    @property
    def drafts_dir(self) -> Path:
        return self.data_dir / "drafts"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.papers_dir.mkdir(parents=True, exist_ok=True)
        self.drafts_dir.mkdir(parents=True, exist_ok=True)

    def scope_id_for_project(self, project_id: str) -> str:
        return f"{self.powercontext_scope_prefix}:{project_id}"


def get_settings() -> Settings:
    """Create and return a fresh Settings instance."""
    return Settings()
