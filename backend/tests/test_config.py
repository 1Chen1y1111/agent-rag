"""验证后端配置模型的关键派生行为。"""

from app.config import Settings


def test_database_url_is_stripped() -> None:
    """数据库连接字符串应清理两端空白，避免 `.env` 手误影响连接。"""
    settings = Settings(
        openai_api_key="test-key",
        database_url="  postgresql://agent_rag:agent_rag@localhost:5432/agent_rag  ",
    )

    assert (
        settings.database_url
        == "postgresql://agent_rag:agent_rag@localhost:5432/agent_rag"
    )
