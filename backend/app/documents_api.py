"""提供上传文档和查询文档列表的 HTTP API。

路由层只负责 FastAPI 依赖装配、请求/响应语义和错误码映射，导入流程交给 service 处理。
"""

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.config import Settings, get_settings
from app.document_ingestion import (
    DocumentIngestionError,
    DocumentIngestionService,
    UnsupportedDocumentError,
)
from app.document_repository import DocumentRecord, DocumentRepository

router = APIRouter(prefix="/api/documents", tags=["documents"])


def get_document_repository(
    settings: Settings = Depends(get_settings),
) -> DocumentRepository:
    """按当前配置创建文档 repository，供请求级依赖注入和测试覆盖。"""
    return DocumentRepository(settings.database_url)


def get_document_ingestion_service(
    settings: Settings = Depends(get_settings),
    repository: DocumentRepository = Depends(get_document_repository),
) -> DocumentIngestionService:
    """组装文档导入 service，保持路由函数只处理 HTTP 语义。"""
    return DocumentIngestionService(settings=settings, repository=repository)


@router.get("", response_model=list[DocumentRecord])
def list_documents(
    service: DocumentIngestionService = Depends(get_document_ingestion_service),
) -> list[DocumentRecord]:
    """返回已上传文档列表和导入状态。"""
    return service.list_documents()


@router.post("", response_model=DocumentRecord, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    service: DocumentIngestionService = Depends(get_document_ingestion_service),
) -> DocumentRecord:
    """接收单个知识库文件并同步完成解析、切块和向量入库。"""
    try:
        return await service.ingest_upload(file)
    except UnsupportedDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except DocumentIngestionError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
