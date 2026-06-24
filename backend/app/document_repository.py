"""管理上传文档的 PostgreSQL 元数据。

本模块只负责文档记录的持久化和状态更新，不保存原始文件内容，也不触发解析或向量入库。
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator, Literal

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

DocumentStatus = Literal["processing", "indexed", "failed"]


class DocumentRecord(BaseModel):
    """表示一次上传文档的元数据和导入状态。"""

    id: int
    file_name: str
    content_type: str
    status: DocumentStatus
    chunk_count: int = Field(ge=0)
    collection_name: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentRepository:
    """封装 PostgreSQL documents 表的创建、查询和状态变更。"""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def initialize(self) -> None:
        """确保 PostgreSQL documents 表存在，供 API 请求懒加载使用。"""
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id BIGSERIAL PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('processing', 'indexed', 'failed')
                    ),
                    chunk_count INTEGER NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
                    collection_name TEXT,
                    error_message TEXT,
                    created_at TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL
                )
                """
            )
            connection.commit()

    def create_document(self, *, file_name: str, content_type: str) -> DocumentRecord:
        """创建 processing 状态的文档记录，表示上传导入流程已经开始。"""
        self.initialize()
        now = _utc_now()
        with self._connect() as connection:
            row = connection.execute(
                """
                INSERT INTO documents (
                    file_name,
                    content_type,
                    status,
                    chunk_count,
                    created_at,
                    updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (file_name, content_type, "processing", 0, now, now),
            ).fetchone()
            connection.commit()
        return _row_to_record(row)

    def mark_indexed(
        self, *, document_id: int, chunk_count: int, collection_name: str
    ) -> DocumentRecord:
        """将文档标记为已入库，并记录写入的 chunk 数和 Milvus collection。"""
        self.initialize()
        now = _utc_now()
        with self._connect() as connection:
            row = connection.execute(
                """
                UPDATE documents
                SET status = %s,
                    chunk_count = %s,
                    collection_name = %s,
                    error_message = NULL,
                    updated_at = %s
                WHERE id = %s
                RETURNING *
                """,
                ("indexed", chunk_count, collection_name, now, document_id),
            ).fetchone()
            connection.commit()
        return _require_row(row, document_id)

    def mark_failed(self, *, document_id: int, error_message: str) -> DocumentRecord:
        """将文档标记为失败，保留错误摘要供列表接口展示和排查。"""
        self.initialize()
        now = _utc_now()
        with self._connect() as connection:
            row = connection.execute(
                """
                UPDATE documents
                SET status = %s,
                    error_message = %s,
                    updated_at = %s
                WHERE id = %s
                RETURNING *
                """,
                ("failed", error_message, now, document_id),
            ).fetchone()
            connection.commit()
        return _require_row(row, document_id)

    def get_document(self, document_id: int) -> DocumentRecord:
        """按主键读取单条文档记录，供状态更新后返回最新数据。"""
        self.initialize()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = %s",
                (document_id,),
            ).fetchone()
        return _require_row(row, document_id)

    def list_documents(self) -> list[DocumentRecord]:
        """按创建时间倒序返回文档列表，用于 API 展示最近上传记录。"""
        self.initialize()
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM documents ORDER BY created_at DESC, id DESC"
            ).fetchall()
        return [_row_to_record(row) for row in rows]

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection]:
        """打开短生命周期 PostgreSQL 连接，避免请求之间共享连接状态。"""
        connection = psycopg.connect(self.database_url, row_factory=dict_row)
        try:
            yield connection
        finally:
            connection.close()


def _require_row(row: dict[str, object] | None, document_id: int) -> DocumentRecord:
    """将可能为空的 SQL 返回值转为文档记录，不存在时给出明确异常。"""
    if row is None:
        raise LookupError(f"Document not found: {document_id}")
    return _row_to_record(row)


def _row_to_record(row: dict[str, object] | None) -> DocumentRecord:
    """将 PostgreSQL dict row 转换为 API 可直接序列化的 Pydantic 模型。"""
    if row is None:
        raise LookupError("Document row is empty")
    return DocumentRecord(**row)


def _utc_now() -> datetime:
    """生成 UTC 时间对象，交给 PostgreSQL 作为 TIMESTAMPTZ 保存。"""
    return datetime.now(timezone.utc)
