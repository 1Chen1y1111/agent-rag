"""验证 RAG 问答 service 的 prompt 组装、兜底回答和来源转换。"""

from app.config import Settings
from app.rag_service import (
    NO_CONTEXT_ANSWER,
    RagService,
    build_rag_messages,
    retrieval_result_to_source,
)
from app.vector_store import RetrievalResult


def test_build_rag_messages_includes_context_and_question() -> None:
    """prompt 应同时包含知识库片段、来源 metadata 和用户问题。"""
    result = RetrievalResult(
        content="SDK version requires Python 3.13 or later.",
        score=0.12,
        metadata={
            "document_name": "sdk-guide.pdf",
            "page_number": 1,
            "chunk_index": 0,
        },
    )

    messages = build_rag_messages(
        "Which Python version does the SDK require?",
        [result],
    )

    assert "只依据提供的知识库片段回答" in str(messages[0].content)
    assert "sdk-guide.pdf" in str(messages[1].content)
    assert "Python 3.13" in str(messages[1].content)
    assert "Which Python version" in str(messages[1].content)


def test_rag_service_returns_fallback_when_retrieval_is_empty() -> None:
    """没有检索命中时，service 应返回友好兜底且不调用聊天模型。"""
    service = RagService(
        settings=Settings(openai_api_key="test-key"),
        retriever=lambda question: [],
        chat_invoker=lambda messages: "should not be used",
    )

    answer = service.answer("unknown question")

    assert answer.answer == NO_CONTEXT_ANSWER
    assert answer.sources == []


def test_rag_service_uses_retrieval_context_to_answer() -> None:
    """有检索命中时，service 应调用聊天模型并返回来源片段。"""
    result = RetrievalResult(
        content="SDK version requires Python 3.13 or later.",
        score=0.12,
        metadata={
            "document_name": "sdk-guide.pdf",
            "source_path": "upload://documents/1",
            "page_number": 1,
            "chunk_index": 0,
        },
    )
    captured: dict[str, object] = {}

    def fake_chat_invoker(messages):
        captured["messages"] = messages
        return "The SDK requires Python 3.13 or later."

    service = RagService(
        settings=Settings(openai_api_key="test-key"),
        retriever=lambda question: [result],
        chat_invoker=fake_chat_invoker,
    )

    answer = service.answer("Which Python version does the SDK require?")

    assert "Python 3.13" in answer.answer
    assert answer.sources[0].document_name == "sdk-guide.pdf"
    assert answer.sources[0].source_path == "upload://documents/1"
    assert captured["messages"]


def test_rag_service_streams_tokens_then_sources() -> None:
    """流式问答应先输出 token 事件，最后输出 sources 和 done。"""
    result = RetrievalResult(
        content="SDK version requires Python 3.13 or later.",
        score=0.12,
        metadata={
            "document_name": "sdk-guide.pdf",
            "page_number": 1,
            "chunk_index": 0,
        },
    )
    service = RagService(
        settings=Settings(openai_api_key="test-key"),
        retriever=lambda question: [result],
        streaming_chat_invoker=lambda messages: ["The SDK ", "requires Python 3.13."],
    )

    events = list(service.stream_answer("Which Python version does the SDK require?"))

    assert events[0].startswith("event: token")
    assert '"content": "The SDK "' in events[0]
    assert events[1].startswith("event: token")
    assert "Python 3.13" in events[1]
    assert events[2].startswith("event: sources")
    assert "sdk-guide.pdf" in events[2]
    assert events[3] == "event: done\ndata: {}\n\n"


def test_rag_service_streams_fallback_when_retrieval_is_empty() -> None:
    """无检索命中时，流式问答应输出兜底答案和空来源。"""
    service = RagService(
        settings=Settings(openai_api_key="test-key"),
        retriever=lambda question: [],
        streaming_chat_invoker=lambda messages: ["should not be used"],
    )

    events = list(service.stream_answer("unknown question"))

    assert NO_CONTEXT_ANSWER in events[0]
    assert events[1] == 'event: sources\ndata: {"sources": []}\n\n'
    assert events[2] == "event: done\ndata: {}\n\n"


def test_retrieval_result_to_source_keeps_metadata() -> None:
    """检索结果转来源时，应保留常用来源字段和完整 metadata。"""
    result = RetrievalResult(
        content="FAQ answer",
        score=0.2,
        metadata={
            "document_name": "faq.txt",
            "paragraph_index": 2,
            "chunk_index": 1,
            "custom": "value",
        },
    )

    source = retrieval_result_to_source(result)

    assert source.document_name == "faq.txt"
    assert source.paragraph_index == 2
    assert source.chunk_index == 1
    assert source.metadata["custom"] == "value"
