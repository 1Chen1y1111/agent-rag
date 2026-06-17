from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings

app = FastAPI(title="Agent RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    settings = get_settings()
    return {"status": "ok", "service": settings.service_name}


@app.get("/api/config/status")
def config_status() -> dict[str, object]:
    settings = get_settings()
    return {
        "rag_ready": settings.rag_ready,
        "missing_required": settings.missing_required_config,
        "openai_base_url": str(settings.openai_base_url),
        "chat_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
        "milvus_uri": settings.milvus_uri,
        "rag_top_k": settings.rag_top_k,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
    }
