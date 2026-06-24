"""集中管理运行配置，负责从环境变量和 `.env` 读取后端设置。

本模块只暴露配置值和就绪状态，不负责连接外部模型或 Milvus。
"""

from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import Field, HttpUrl, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
API_KEY_PLACEHOLDERS = {"", "replace-with-your-api-key"}


class Settings(BaseSettings):
    """后端运行配置模型，统一定义默认值、类型约束和基础校验。"""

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
    milvus_collection: str = "agent_rag_chunks"
    database_url: str = "postgresql://agent_rag:agent_rag@localhost:5432/agent_rag"
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_score_threshold: float = Field(default=0.35, ge=0, le=1)
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)

    @field_validator(
        "openai_api_key",
        "chat_model",
        "embedding_model",
        "milvus_uri",
        "milvus_collection",
        "database_url",
    )
    @classmethod
    def strip_text(cls, value: str) -> str:
        """清理字符串配置两端空白，避免 `.env` 中的误输入影响校验。"""
        return value.strip()

    @field_validator("chunk_overlap")
    @classmethod
    def chunk_overlap_must_be_smaller_than_chunk_size(cls, value: int, info) -> int:
        """确保切块重叠小于切块大小，避免后续切块循环无法向前推进。"""
        chunk_size = info.data.get("chunk_size")
        if chunk_size is not None and value >= chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return value

    @property
    def missing_required_config(self) -> list[str]:
        """列出 RAG 链路启动前必须补齐的配置项名称。"""
        missing: list[str] = []
        if self.openai_api_key in API_KEY_PLACEHOLDERS:
            missing.append("OPENAI_API_KEY")
        if not self.chat_model:
            missing.append("CHAT_MODEL")
        if not self.embedding_model:
            missing.append("EMBEDDING_MODEL")
        if not self.milvus_uri:
            missing.append("MILVUS_URI")
        if not self.milvus_collection:
            missing.append("MILVUS_COLLECTION")
        if not self.database_url:
            missing.append("DATABASE_URL")
        return missing

    @property
    def rag_ready(self) -> bool:
        """表示当前配置是否足够启动真实 RAG 检索和生成链路。"""
        return not self.missing_required_config

    def require_rag_config(self) -> Self:
        """在进入真实 RAG 流程前强制校验关键配置，失败时给出缺失项。"""
        missing = self.missing_required_config
        if missing:
            names = ", ".join(missing)
            raise RuntimeError(f"Missing required RAG configuration: {names}")
        return self


@lru_cache
def get_settings() -> Settings:
    """返回进程内缓存的配置对象，避免每次请求重复解析 `.env`。"""
    return Settings()


def main() -> None:
    """命令行配置检查入口，用于本地启动前快速发现缺失或非法配置。"""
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
    print(f"milvus_collection={settings.milvus_collection}")
    print(f"database_url_configured={bool(settings.database_url)}")
    print(f"rag_top_k={settings.rag_top_k}")
    print(f"chunk_size={settings.chunk_size}")
    print(f"chunk_overlap={settings.chunk_overlap}")


if __name__ == "__main__":
    main()
