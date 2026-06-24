"""验证单轮 RAG 问答 API 的请求和响应语义。"""

import pytest
from fastapi.testclient import TestClient

from app.chat_api import get_rag_service
from app.main import app
from app.rag_service import RagAnswer, RagSource


class FakeRagService:
    """测试用 RAG service，避免 API 测试连接 Milvus 或真实聊天模型。"""

    def answer(self, question: str) -> RagAnswer:
        """返回包含问题文本和固定来源的假答案。"""
        return RagAnswer(
            answer=f"answer for: {question}",
            sources=[
                RagSource(
                    content="SDK version requires Python 3.13 or later.",
                    score=0.12,
                    document_name="sdk-guide.pdf",
                    page_number=1,
                    chunk_index=0,
                )
            ],
        )


@pytest.fixture(autouse=True)
def clear_dependency_overrides() -> None:
    """每个 API 测试后清空 FastAPI override，避免污染其他测试。"""
    yield
    app.dependency_overrides.clear()


def test_chat_api_returns_answer_and_sources() -> None:
    """POST /api/chat 应返回答案和来源片段。"""
    app.dependency_overrides[get_rag_service] = lambda: FakeRagService()

    client = TestClient(app)
    response = client.post(
        "/api/chat",
        json={"question": "Which Python version does the SDK require?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == (
        "answer for: Which Python version does the SDK require?"
    )
    assert body["sources"][0]["document_name"] == "sdk-guide.pdf"
    assert body["sources"][0]["page_number"] == 1


def test_chat_api_missing_question_returns_422() -> None:
    """缺少 question 字段时，应由请求模型返回 422。"""
    app.dependency_overrides[get_rag_service] = lambda: FakeRagService()

    client = TestClient(app)
    response = client.post("/api/chat", json={})

    assert response.status_code == 422
