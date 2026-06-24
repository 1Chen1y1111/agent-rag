"""封装 Milvus 向量索引与相似度检索能力。

本模块负责把已切好的文档 chunk 转成 LangChain Document 并写入 Milvus，不负责文档上传或聊天生成。
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_milvus import Milvus
from langchain_openai import OpenAIEmbeddings
from pydantic import BaseModel, Field
from pymilvus import MilvusClient, connections
from pymilvus.decorators import PyMilvusDeprecationWarning

from app.config import Settings, get_settings
from app.document_processing import DocumentChunk, chunk_document

DEFAULT_INDEX_PARAMS = {"index_type": "FLAT", "metric_type": "L2"}
DEFAULT_SEARCH_PARAMS = {"metric_type": "L2"}


class IndexingResult(BaseModel):
    """表示一次文档向量入库的结果摘要。"""

    collection_name: str
    indexed_chunks: int = Field(ge=0)
    ids: list[str]


class RetrievalResult(BaseModel):
    """表示一次 Milvus 相似度检索命中的 chunk 及其来源信息。"""

    content: str
    score: float
    metadata: dict[str, Any]


def build_openai_embeddings(settings: Settings) -> OpenAIEmbeddings:
    """创建 embedding 客户端，并直接向 OpenAI-compatible API 发送原始文本。"""
    settings.require_rag_config()
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        base_url=str(settings.openai_base_url),
        check_embedding_ctx_length=False,
        tiktoken_enabled=False,
    )


def build_milvus_vector_store(
    embeddings: Embeddings,
    settings: Settings,
    *,
    collection_name: str | None = None,
    drop_old: bool = False,
) -> Milvus:
    """创建 Milvus VectorStore，统一索引参数、连接参数和 metadata 存储策略。"""
    connection_args = {"uri": settings.milvus_uri}
    target_collection = collection_name or settings.milvus_collection
    if drop_old:
        drop_milvus_collection(settings, collection_name=target_collection)

    with _suppress_pymilvus_orm_warnings():
        _prepare_orm_connection(connection_args)
        vector_store = Milvus(
            embedding_function=embeddings,
            collection_name=target_collection,
            connection_args=connection_args,
            consistency_level="Strong",
            index_params=DEFAULT_INDEX_PARAMS,
            search_params=DEFAULT_SEARCH_PARAMS,
            drop_old=False,
            auto_id=False,
            enable_dynamic_field=True,
        )
        _ensure_orm_connection(vector_store.alias, connection_args)
    return vector_store


def drop_milvus_collection(
    settings: Settings, *, collection_name: str | None = None
) -> None:
    """直接通过 MilvusClient 删除 collection，用于重置验收数据和测试清理。"""
    target_collection = collection_name or settings.milvus_collection
    client = MilvusClient(uri=settings.milvus_uri)
    if client.has_collection(target_collection):
        client.drop_collection(target_collection)


def chunk_to_document(chunk: DocumentChunk) -> Document:
    """将内部 chunk 模型转换成 LangChain Document，保留可追溯来源 metadata。"""
    metadata = chunk.model_dump(exclude={"content"}, exclude_none=True)
    return Document(page_content=chunk.content, metadata=metadata)


def make_chunk_id(chunk: DocumentChunk) -> str:
    """生成稳定主键，确保同一 chunk 在重复索引时有可追踪身份。"""
    payload = chunk.model_dump(mode="json", exclude_none=True)
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def index_paths(
    paths: list[Path],
    embeddings: Embeddings,
    settings: Settings,
    *,
    collection_name: str | None = None,
    drop_old: bool = False,
) -> IndexingResult:
    """解析并索引多个本地文档路径，返回写入 Milvus 的 chunk 数和主键。"""
    chunks = _load_chunks(paths, settings)
    return index_chunks(
        chunks,
        embeddings,
        settings,
        collection_name=collection_name,
        drop_old=drop_old,
    )


def index_chunks(
    chunks: list[DocumentChunk],
    embeddings: Embeddings,
    settings: Settings,
    *,
    collection_name: str | None = None,
    drop_old: bool = False,
) -> IndexingResult:
    """索引已解析好的 chunk，供 CLI 路径和上传 API 复用同一入库逻辑。"""
    if not chunks:
        raise ValueError("No chunks were produced from the provided documents")

    vector_store = build_milvus_vector_store(
        embeddings,
        settings,
        collection_name=collection_name,
        drop_old=drop_old,
    )
    documents = [chunk_to_document(chunk) for chunk in chunks]
    ids = [make_chunk_id(chunk) for chunk in chunks]
    with _suppress_pymilvus_orm_warnings():
        inserted_ids = vector_store.add_documents(documents=documents, ids=ids)

    return IndexingResult(
        collection_name=collection_name or settings.milvus_collection,
        indexed_chunks=len(inserted_ids),
        ids=inserted_ids,
    )


def search_similar(
    query: str,
    embeddings: Embeddings,
    settings: Settings,
    *,
    collection_name: str | None = None,
    top_k: int | None = None,
) -> list[RetrievalResult]:
    """在 Milvus 中执行相似度检索，返回按向量距离排序的结果。"""
    vector_store = build_milvus_vector_store(
        embeddings,
        settings,
        collection_name=collection_name,
    )
    with _suppress_pymilvus_orm_warnings():
        results = vector_store.similarity_search_with_score(
            query,
            k=top_k or settings.rag_top_k,
        )
    return [
        RetrievalResult(
            content=document.page_content,
            score=float(score),
            metadata=dict(document.metadata),
        )
        for document, score in results
    ]


def _load_chunks(paths: list[Path], settings: Settings) -> list[DocumentChunk]:
    """按当前配置切分多个文档，供入库流程统一消费。"""
    chunks: list[DocumentChunk] = []
    for path in paths:
        chunks.extend(
            chunk_document(
                path,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
        )
    return chunks


def _ensure_orm_connection(alias: str, connection_args: dict[str, str]) -> None:
    """兼容 LangChain Milvus 内部仍使用 ORM Collection 的代码路径。"""
    if connections.has_connection(alias):
        return
    connections.connect(alias=alias, **connection_args)


def _prepare_orm_connection(connection_args: dict[str, str]) -> None:
    """在构造 VectorStore 前注册 ORM alias，避免读取已有 collection 时无连接。"""
    client = MilvusClient(**connection_args)
    _ensure_orm_connection(client._using, connection_args)


@contextmanager
def _suppress_pymilvus_orm_warnings():
    """屏蔽当前 langchain-milvus 内部 ORM 兼容路径产生的弃用提示。"""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=PyMilvusDeprecationWarning)
        yield


def main() -> None:
    """向量库 CLI 入口，支持样例文档入库和相似度检索验收。"""
    parser = argparse.ArgumentParser(
        description="Index and search documents in Milvus."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index documents into Milvus")
    index_parser.add_argument("paths", nargs="+", type=Path)
    index_parser.add_argument("--collection", default=None)
    index_parser.add_argument("--reset", action="store_true")

    search_parser = subparsers.add_parser("search", help="Search indexed documents")
    search_parser.add_argument("query")
    search_parser.add_argument("--collection", default=None)
    search_parser.add_argument("--top-k", type=int, default=None)

    args = parser.parse_args()
    settings = get_settings().require_rag_config()

    embeddings = build_openai_embeddings(settings)

    if args.command == "index":
        result = index_paths(
            args.paths,
            embeddings,
            settings,
            collection_name=args.collection,
            drop_old=args.reset,
        )
        print(result.model_dump_json(indent=2))
        return

    results = search_similar(
        args.query,
        embeddings,
        settings,
        collection_name=args.collection,
        top_k=args.top_k,
    )
    print(
        json.dumps(
            [result.model_dump() for result in results], ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
