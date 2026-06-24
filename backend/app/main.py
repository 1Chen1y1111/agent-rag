"""FastAPI 应用入口，负责组装应用实例和基础 API。

业务能力应放在独立 service 或 router 中，这里只保留跨应用的装配逻辑。
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.chat_api import router as chat_router
from app.config import get_settings
from app.documents_api import router as documents_router

app = FastAPI(title="Agent RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)
app.include_router(documents_router)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    """返回服务存活状态，用于前端启动页和本地验收。"""
    settings = get_settings()
    return {"status": "ok", "service": settings.service_name}


@app.get("/api/config/status")
def config_status() -> dict[str, object]:
    """返回非敏感配置状态，帮助判断 RAG 链路是否具备启动条件。"""
    settings = get_settings()
    return {
        "rag_ready": settings.rag_ready,
        "missing_required": settings.missing_required_config,
        "openai_base_url": str(settings.openai_base_url),
        "chat_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
        "milvus_uri": settings.milvus_uri,
        "milvus_collection": settings.milvus_collection,
        "database_url_configured": bool(settings.database_url),
        "rag_top_k": settings.rag_top_k,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
    }
