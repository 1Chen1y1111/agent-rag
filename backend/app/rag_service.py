"""编排单轮 RAG 问答流程。

本模块负责检索知识库、构造受约束 prompt 并调用聊天模型，不保存会话历史，也不处理 HTTP 细节。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
import json
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.config import Settings
from app.vector_store import (
    RetrievalResult,
    build_openai_embeddings,
    search_similar,
)

NO_CONTEXT_ANSWER = (
    "我暂时没有在知识库中找到足够相关的资料。"
    "你可以补充更多问题细节，或先上传相关文档后再问。"
)

SYSTEM_PROMPT = """你是一个亲切、可靠的知识库助手，回答要像真人同事一样自然。
你必须只依据提供的知识库片段回答；如果资料不足，要明确说明缺少依据，并引导用户补充信息。
不要编造来源、版本号、步骤或配置。回答尽量简洁，但要把关键结论说清楚。"""


class RagSource(BaseModel):
    """表示问答答案引用到的知识库来源片段。"""

    content: str
    score: float
    document_name: str | None = None
    source_path: str | None = None
    page_number: int | None = None
    paragraph_index: int | None = None
    chunk_index: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RagAnswer(BaseModel):
    """表示单轮 RAG 问答响应，包含答案和可追溯来源。"""

    answer: str
    sources: list[RagSource]


Retriever = Callable[[str], list[RetrievalResult]]
ChatInvoker = Callable[[list[BaseMessage]], str]
StreamingChatInvoker = Callable[[list[BaseMessage]], Iterable[str]]


class RagService:
    """协调向量检索和聊天模型调用，输出单轮问答结果。"""

    def __init__(
        self,
        *,
        settings: Settings,
        retriever: Retriever | None = None,
        chat_invoker: ChatInvoker | None = None,
        streaming_chat_invoker: StreamingChatInvoker | None = None,
    ) -> None:
        self.settings = settings
        self._retriever = retriever
        self._chat_invoker = chat_invoker
        self._streaming_chat_invoker = streaming_chat_invoker

    def answer(self, question: str) -> RagAnswer:
        """根据用户问题检索知识库并生成答案；空问题会被拒绝。"""
        normalized_question = normalize_question(question)
        results = self._retrieve(normalized_question)
        sources = [retrieval_result_to_source(result) for result in results]
        if not results:
            return RagAnswer(answer=NO_CONTEXT_ANSWER, sources=[])

        messages = build_rag_messages(normalized_question, results)
        answer = self._invoke_chat(messages).strip()
        if not answer:
            answer = NO_CONTEXT_ANSWER
        return RagAnswer(answer=answer, sources=sources)

    def stream_answer(self, question: str) -> Iterable[str]:
        """根据用户问题生成 SSE 事件流；先输出答案片段，最后输出来源和结束事件。"""
        normalized_question = normalize_question(question)
        results = self._retrieve(normalized_question)
        sources = [retrieval_result_to_source(result) for result in results]
        if not results:
            return stream_sse_events([NO_CONTEXT_ANSWER], sources)

        messages = build_rag_messages(normalized_question, results)
        return stream_sse_events(self._stream_chat(messages), sources)

    def _retrieve(self, question: str) -> list[RetrievalResult]:
        """执行知识库检索；测试可注入 retriever 避免连接 Milvus。"""
        if self._retriever is not None:
            return self._retriever(question)

        embeddings = build_openai_embeddings(self.settings)
        return search_similar(
            question,
            embeddings,
            self.settings,
            top_k=self.settings.rag_top_k,
        )

    def _invoke_chat(self, messages: list[BaseMessage]) -> str:
        """调用聊天模型；测试可注入 chat_invoker 避免消耗真实模型。"""
        if self._chat_invoker is not None:
            return self._chat_invoker(messages)

        chat_model = build_chat_model(self.settings)
        response = chat_model.invoke(messages)
        return _message_content_to_text(response.content)

    def _stream_chat(self, messages: list[BaseMessage]) -> Iterable[str]:
        """流式调用聊天模型；测试可注入 streaming_chat_invoker 避免真实流式请求。"""
        if self._streaming_chat_invoker is not None:
            return self._streaming_chat_invoker(messages)
        return stream_chat_model(self.settings, messages)


def build_chat_model(settings: Settings) -> ChatOpenAI:
    """创建 OpenAI-compatible 聊天模型客户端，用于非流式问答。"""
    settings.require_rag_config()
    return ChatOpenAI(
        model=settings.chat_model,
        api_key=settings.openai_api_key,
        base_url=str(settings.openai_base_url),
        temperature=0.2,
    )


def stream_chat_model(
    settings: Settings,
    messages: list[BaseMessage],
) -> Iterable[str]:
    """创建聊天模型并逐段产出模型流式响应文本。"""
    chat_model = build_chat_model(settings)
    for chunk in chat_model.stream(messages):
        text = _message_content_to_text(chunk.content)
        if text:
            yield text


def normalize_question(question: str) -> str:
    """清理用户问题并拒绝空问题，保证检索和 prompt 看到的是有效文本。"""
    normalized_question = question.strip()
    if not normalized_question:
        raise ValueError("Question must not be empty")
    return normalized_question


def build_rag_messages(
    question: str,
    retrieval_results: list[RetrievalResult],
) -> list[BaseMessage]:
    """将问题和检索片段组装为受知识库约束的聊天模型 messages。"""
    context = format_retrieval_context(retrieval_results)
    user_prompt = f"""知识库片段：
{context}

用户问题：
{question}

请基于上面的知识库片段回答。"""
    return [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]


def format_retrieval_context(retrieval_results: list[RetrievalResult]) -> str:
    """把检索结果格式化为 prompt 上下文，保留来源序号和 metadata 摘要。"""
    blocks: list[str] = []
    for index, result in enumerate(retrieval_results, start=1):
        label = _format_source_label(result)
        blocks.append(
            f"[{index}] {label}\n"
            f"score: {result.score}\n"
            f"content:\n{result.content}"
        )
    return "\n\n".join(blocks)


def stream_sse_events(
    token_chunks: Iterable[str],
    sources: list[RagSource],
) -> Iterable[str]:
    """将模型文本片段和最终来源转换为 SSE wire format。"""
    emitted_token = False
    for chunk in token_chunks:
        if not chunk:
            continue
        emitted_token = True
        yield format_sse_event("token", {"content": chunk})

    if not emitted_token:
        yield format_sse_event("token", {"content": NO_CONTEXT_ANSWER})

    yield format_sse_event(
        "sources",
        {"sources": [source.model_dump(mode="json") for source in sources]},
    )
    yield format_sse_event("done", {})


def format_sse_event(event: str, data: dict[str, Any]) -> str:
    """把事件名和 JSON 数据编码成 text/event-stream 片段。"""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def retrieval_result_to_source(result: RetrievalResult) -> RagSource:
    """将向量检索结果转换为 API 响应中的引用来源。"""
    metadata = dict(result.metadata)
    return RagSource(
        content=result.content,
        score=result.score,
        document_name=_metadata_str(metadata, "document_name"),
        source_path=_metadata_str(metadata, "source_path"),
        page_number=_metadata_int(metadata, "page_number"),
        paragraph_index=_metadata_int(metadata, "paragraph_index"),
        chunk_index=_metadata_int(metadata, "chunk_index"),
        metadata=metadata,
    )


def _format_source_label(result: RetrievalResult) -> str:
    """生成 prompt 中的人类可读来源标签，便于模型引用具体片段。"""
    metadata = result.metadata
    document_name = metadata.get("document_name") or "unknown document"
    location_parts: list[str] = []
    if metadata.get("page_number") is not None:
        location_parts.append(f"page {metadata['page_number']}")
    if metadata.get("paragraph_index") is not None:
        location_parts.append(f"paragraph {metadata['paragraph_index']}")
    if metadata.get("chunk_index") is not None:
        location_parts.append(f"chunk {metadata['chunk_index']}")
    location = ", ".join(location_parts)
    if location:
        return f"source: {document_name} ({location})"
    return f"source: {document_name}"


def _metadata_str(metadata: dict[str, Any], key: str) -> str | None:
    """从 metadata 中读取字符串字段，避免把空值或复杂对象暴露成主字段。"""
    value = metadata.get(key)
    if isinstance(value, str) and value:
        return value
    return None


def _metadata_int(metadata: dict[str, Any], key: str) -> int | None:
    """从 metadata 中读取整数来源字段，兼容 Milvus 返回的动态 metadata。"""
    value = metadata.get(key)
    if isinstance(value, int):
        return value
    return None


def _message_content_to_text(content: str | list[Any]) -> str:
    """将 LangChain message content 规整成文本，兼容字符串和内容块两种形态。"""
    if isinstance(content, str):
        return content
    return "\n".join(str(item) for item in content)
