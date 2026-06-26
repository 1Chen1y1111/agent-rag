"""提供单轮 RAG 问答 HTTP API。

路由层只负责请求/响应模型、依赖注入和错误码映射，检索与生成流程交给 RAG service。
"""

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.rag_service import RagAnswer, RagService

router = APIRouter(prefix="/api/chat", tags=["chat"])


class ChatRequest(BaseModel):
    """表示单轮问答请求，目前只包含用户问题。"""

    question: str = Field(min_length=1)


def get_rag_service(settings: Settings = Depends(get_settings)) -> RagService:
    """按当前配置创建 RAG service，供请求级依赖注入和测试替换。"""
    return RagService(settings=settings)


@router.post("", response_model=RagAnswer)
def chat(
    request: ChatRequest,
    service: RagService = Depends(get_rag_service),
) -> RagAnswer:
    """接收用户问题并返回基于知识库的非流式答案。"""
    try:
        return service.answer(request.question)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post("/stream")
def stream_chat(
    request: ChatRequest,
    service: RagService = Depends(get_rag_service),
) -> StreamingResponse:
    """接收用户问题并以 SSE 形式返回答案片段和最终来源。"""
    try:
        events = service.stream_answer(request.question)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
