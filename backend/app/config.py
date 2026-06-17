from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import Field, HttpUrl, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
API_KEY_PLACEHOLDERS = {"", "replace-with-your-api-key"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    service_name: str = "agent-rag-api"
    backend_host: str = "127.0.0.1"
    backend_port: int = Field(default=8000, ge=1, le=65535)

    openai_api_key: str = ""
    openai_base_url: HttpUrl = "https://api.openai.com/v1"
    chat_model: str = "gpt-4.1-mini"
    embedding_model: str = "text-embedding-3-small"

    milvus_uri: str = "http://localhost:19530"
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_score_threshold: float = Field(default=0.35, ge=0, le=1)
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)

    @field_validator("openai_api_key", "chat_model", "embedding_model", "milvus_uri")
    @classmethod
    def strip_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("chunk_overlap")
    @classmethod
    def chunk_overlap_must_be_smaller_than_chunk_size(cls, value: int, info) -> int:
        chunk_size = info.data.get("chunk_size")
        if chunk_size is not None and value >= chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return value

    @property
    def missing_required_config(self) -> list[str]:
        missing: list[str] = []
        if self.openai_api_key in API_KEY_PLACEHOLDERS:
            missing.append("OPENAI_API_KEY")
        if not self.chat_model:
            missing.append("CHAT_MODEL")
        if not self.embedding_model:
            missing.append("EMBEDDING_MODEL")
        if not self.milvus_uri:
            missing.append("MILVUS_URI")
        return missing

    @property
    def rag_ready(self) -> bool:
        return not self.missing_required_config

    def require_rag_config(self) -> Self:
        missing = self.missing_required_config
        if missing:
            names = ", ".join(missing)
            raise RuntimeError(f"Missing required RAG configuration: {names}")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


def main() -> None:
    try:
        settings = get_settings().require_rag_config()
    except (RuntimeError, ValidationError) as exc:
        raise SystemExit(f"Config validation failed: {exc}") from exc

    print("Config validation passed")
    print(f"service_name={settings.service_name}")
    print(f"openai_base_url={settings.openai_base_url}")
    print(f"chat_model={settings.chat_model}")
    print(f"embedding_model={settings.embedding_model}")
    print(f"milvus_uri={settings.milvus_uri}")
    print(f"rag_top_k={settings.rag_top_k}")
    print(f"chunk_size={settings.chunk_size}")
    print(f"chunk_overlap={settings.chunk_overlap}")


if __name__ == "__main__":
    main()
