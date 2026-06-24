"""验证文档元数据 repository 的 PostgreSQL 状态流。

默认测试不连接数据库；显式开启集成测试时才访问本地 PostgreSQL。
"""

from __future__ import annotations

import os
from uuid import uuid4

import psycopg
import pytest

from app.document_repository import DocumentRepository


@pytest.mark.skipif(
    os.getenv("RUN_POSTGRES_TESTS") != "1",
    reason="set RUN_POSTGRES_TESTS=1 to run the PostgreSQL integration test",
)
def test_document_repository_tracks_indexed_and_failed_states() -> None:
    """文档记录应能在 PostgreSQL 中完成 processing/indexed/failed 状态流。"""
    database_url = os.getenv(
        "DATABASE_URL",
        "postgresql://agent_rag:agent_rag@localhost:5432/agent_rag",
    )
    repository = DocumentRepository(database_url)
    marker = f"pytest-{uuid4().hex}"

    try:
        repository.initialize()
        indexed_record = repository.create_document(
            file_name=f"{marker}-faq.txt",
            content_type="text/plain",
        )
        failed_record = repository.create_document(
            file_name=f"{marker}-empty.md",
            content_type="text/markdown",
        )

        indexed_record = repository.mark_indexed(
            document_id=indexed_record.id,
            chunk_count=3,
            collection_name="agent_rag_test",
        )
        failed_record = repository.mark_failed(
            document_id=failed_record.id,
            error_message="No chunks were produced",
        )
        documents = [
            document
            for document in repository.list_documents()
            if document.file_name.startswith(marker)
        ]

        assert indexed_record.status == "indexed"
        assert indexed_record.chunk_count == 3
        assert indexed_record.collection_name == "agent_rag_test"
        assert indexed_record.error_message is None
        assert failed_record.status == "failed"
        assert failed_record.error_message == "No chunks were produced"
        assert {document.id for document in documents} == {
            failed_record.id,
            indexed_record.id,
        }
    finally:
        _delete_test_documents(database_url, marker)


def _delete_test_documents(database_url: str, marker: str) -> None:
    """清理本测试创建的唯一前缀文档，避免污染本地验收数据。"""
    with psycopg.connect(database_url) as connection:
        connection.execute(
            "DELETE FROM documents WHERE file_name LIKE %s",
            (f"{marker}%",),
        )
        connection.commit()
