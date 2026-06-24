"""编排上传文档的解析、向量入库和元数据状态更新。

本模块承接 API 层传入的 UploadFile，边界止于导入流程编排，不负责 HTTP 响应格式。
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import UploadFile

from app.config import Settings
from app.document_processing import DocumentChunk, chunk_document, detect_document_type
from app.document_repository import DocumentRecord, DocumentRepository
from app.vector_store import build_openai_embeddings, index_chunks


class UnsupportedDocumentError(ValueError):
    """表示上传文件类型不在当前知识库导入范围内。"""


class DocumentIngestionError(RuntimeError):
    """表示文档已进入导入流程，但解析或向量入库阶段失败。"""


class DocumentIngestionService:
    """协调上传文件、PostgreSQL 文档记录和 Milvus 向量入库。"""

    def __init__(self, *, settings: Settings, repository: DocumentRepository) -> None:
        self.settings = settings
        self.repository = repository

    def list_documents(self) -> list[DocumentRecord]:
        """返回当前 PostgreSQL 中的上传文档记录，不触发外部服务调用。"""
        return self.repository.list_documents()

    async def ingest_upload(self, file: UploadFile) -> DocumentRecord:
        """同步导入单个上传文件，成功时返回 indexed 状态的文档记录。"""
        file_name = _normalize_upload_filename(file.filename)
        _validate_supported_file(file_name)

        record = self.repository.create_document(
            file_name=file_name,
            content_type=file.content_type or "application/octet-stream",
        )

        try:
            uploaded_bytes = await file.read()
            chunks = _chunk_uploaded_bytes(
                file_name,
                uploaded_bytes,
                settings=self.settings,
                document_id=record.id,
            )
            embeddings = build_openai_embeddings(self.settings)
            index_result = index_chunks(
                chunks,
                embeddings,
                self.settings,
            )
        except Exception as exc:
            self.repository.mark_failed(
                document_id=record.id,
                error_message=str(exc),
            )
            raise DocumentIngestionError(f"Document ingestion failed: {exc}") from exc

        return self.repository.mark_indexed(
            document_id=record.id,
            chunk_count=index_result.indexed_chunks,
            collection_name=index_result.collection_name,
        )


def _normalize_upload_filename(file_name: str | None) -> str:
    """清理浏览器上传文件名，只保留 basename，避免客户端路径进入元数据。"""
    normalized = Path((file_name or "").replace("\\", "/")).name
    if not normalized:
        raise UnsupportedDocumentError("Uploaded file must have a file name")
    return normalized


def _validate_supported_file(file_name: str) -> None:
    """在创建文档记录前校验扩展名，避免无效上传污染导入列表。"""
    try:
        detect_document_type(Path(file_name))
    except ValueError as exc:
        raise UnsupportedDocumentError(str(exc)) from exc


def _chunk_uploaded_bytes(
    file_name: str,
    uploaded_bytes: bytes,
    *,
    settings: Settings,
    document_id: int,
) -> list[DocumentChunk]:
    """将上传内容写入临时文件复用现有解析器，再改写来源 metadata。"""
    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / file_name
        temp_path.write_bytes(uploaded_bytes)
        chunks = chunk_document(
            temp_path,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    return [
        chunk.model_copy(
            update={
                "source_path": f"upload://documents/{document_id}",
                "document_name": file_name,
            }
        )
        for chunk in chunks
    ]
