"""验证文档上传 API 的请求语义和最小导入闭环。

测试通过替换 embedding 与入库函数避免依赖真实 OpenAI-compatible API 或 Milvus。
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.document_repository import DocumentRecord
from app.documents_api import get_document_repository
import app.document_ingestion as document_ingestion
from app.main import app
from app.vector_store import IndexingResult


SAMPLES_DIR = Path(__file__).resolve().parents[2] / "samples" / "knowledge"


class FakeDocumentRepository:
    """测试用内存 repository，只模拟 API 导入流程需要的状态变更。"""

    def __init__(self) -> None:
        self.records: list[DocumentRecord] = []
        self.next_id = 1

    def create_document(self, *, file_name: str, content_type: str) -> DocumentRecord:
        """创建 processing 状态记录，用于模拟真实 repository 的起始状态。"""
        now = datetime.now(timezone.utc)
        record = DocumentRecord(
            id=self.next_id,
            file_name=file_name,
            content_type=content_type,
            status="processing",
            chunk_count=0,
            created_at=now,
            updated_at=now,
        )
        self.next_id += 1
        self.records.append(record)
        return record

    def mark_indexed(
        self, *, document_id: int, chunk_count: int, collection_name: str
    ) -> DocumentRecord:
        """把内存记录更新为 indexed，保持和真实 repository 相同的返回语义。"""
        record = self._get(document_id)
        updated = record.model_copy(
            update={
                "status": "indexed",
                "chunk_count": chunk_count,
                "collection_name": collection_name,
                "error_message": None,
                "updated_at": datetime.now(timezone.utc),
            }
        )
        self._replace(updated)
        return updated

    def mark_failed(self, *, document_id: int, error_message: str) -> DocumentRecord:
        """把内存记录更新为 failed，用于覆盖导入失败分支。"""
        record = self._get(document_id)
        updated = record.model_copy(
            update={
                "status": "failed",
                "error_message": error_message,
                "updated_at": datetime.now(timezone.utc),
            }
        )
        self._replace(updated)
        return updated

    def list_documents(self) -> list[DocumentRecord]:
        """按真实接口语义返回倒序文档列表。"""
        return list(reversed(self.records))

    def _get(self, document_id: int) -> DocumentRecord:
        """按 id 查找内存记录，模拟不存在时的 repository 异常。"""
        for record in self.records:
            if record.id == document_id:
                return record
        raise LookupError(f"Document not found: {document_id}")

    def _replace(self, updated_record: DocumentRecord) -> None:
        """用更新后的不可变模型替换旧记录。"""
        self.records = [
            updated_record if record.id == updated_record.id else record
            for record in self.records
        ]


@pytest.fixture(autouse=True)
def clear_dependency_overrides() -> None:
    """每个 API 测试后清空 FastAPI override，避免污染其他测试。"""
    yield
    app.dependency_overrides.clear()


def test_upload_document_indexes_chunks_and_lists_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """上传支持格式时，应完成解析入库并在列表接口返回 indexed 状态。"""
    settings = Settings(
        openai_api_key="test-key",
        database_url="postgresql://test:test@localhost:5432/test",
    )
    repository = FakeDocumentRepository()
    captured: dict[str, Any] = {}

    def fake_index_chunks(
        chunks: list[Any],
        embeddings: object,
        settings: Settings,
        **kwargs: object,
    ) -> IndexingResult:
        captured["chunks"] = chunks
        return IndexingResult(
            collection_name=settings.milvus_collection,
            indexed_chunks=len(chunks),
            ids=[f"chunk-{index}" for index, _ in enumerate(chunks)],
        )

    monkeypatch.setattr(
        document_ingestion,
        "build_openai_embeddings",
        lambda settings: object(),
    )
    monkeypatch.setattr(document_ingestion, "index_chunks", fake_index_chunks)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_document_repository] = lambda: repository

    client = TestClient(app)
    response = client.post(
        "/api/documents",
        files={
            "file": (
                "faq.txt",
                (SAMPLES_DIR / "faq.txt").read_bytes(),
                "text/plain",
            )
        },
    )
    list_response = client.get("/api/documents")

    assert response.status_code == 201
    body = response.json()
    assert body["file_name"] == "faq.txt"
    assert body["status"] == "indexed"
    assert body["chunk_count"] == len(captured["chunks"])
    assert body["collection_name"] == settings.milvus_collection
    assert captured["chunks"][0].document_name == "faq.txt"
    assert captured["chunks"][0].source_path == f"upload://documents/{body['id']}"
    assert list_response.status_code == 200
    assert list_response.json()[0]["id"] == body["id"]


def test_upload_rejects_unsupported_document_without_record() -> None:
    """上传不支持的扩展名时，应返回 400 且不创建文档记录。"""
    settings = Settings(
        openai_api_key="test-key",
        database_url="postgresql://test:test@localhost:5432/test",
    )
    repository = FakeDocumentRepository()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_document_repository] = lambda: repository

    client = TestClient(app)
    response = client.post(
        "/api/documents",
        files={
            "file": (
                "notes.docx",
                b"hello",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 400
    assert "Unsupported document type" in response.json()["detail"]
    assert repository.list_documents() == []
