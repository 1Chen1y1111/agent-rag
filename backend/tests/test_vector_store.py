"""验证向量库适配层的数据转换，并可选连接 Milvus 做端到端检索。"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.document_processing import chunk_document
from app.vector_store import (
    build_openai_embeddings,
    chunk_to_document,
    drop_milvus_collection,
    index_paths,
    make_chunk_id,
    search_similar,
)

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "samples" / "knowledge"


class KeywordEmbeddings(Embeddings):
    """测试用确定性 embedding，让关键词匹配在无真实 API Key 时也可验收。"""

    vocabulary = (
        "sdk",
        "python",
        "version",
        "streaming",
        "sse",
        "knowledge",
        "human",
        "support",
        "openai",
        "embedding",
    )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """将多段文本映射到固定词表计数向量。"""
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """将查询文本映射到和文档相同空间的固定词表计数向量。"""
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        """统计词表命中次数，作为 Milvus 集成测试中的稳定向量。"""
        lower_text = text.lower()
        return [float(lower_text.count(token)) for token in self.vocabulary]


def test_chunk_to_document_keeps_source_metadata() -> None:
    chunks = chunk_document(SAMPLES_DIR / "sdk-guide.pdf", chunk_size=800, chunk_overlap=120)

    document = chunk_to_document(chunks[0])

    assert document.page_content.startswith("SDK version requires Python 3.13")
    assert document.metadata["document_name"] == "sdk-guide.pdf"
    assert document.metadata["page_number"] == 1
    assert "paragraph_index" not in document.metadata


def test_make_chunk_id_is_stable_for_same_chunk() -> None:
    chunk = chunk_document(SAMPLES_DIR / "handbook.md", chunk_size=800, chunk_overlap=120)[0]

    assert make_chunk_id(chunk) == make_chunk_id(chunk)


def test_openai_embeddings_send_raw_text_to_compatible_api() -> None:
    settings = Settings(openai_api_key="test-key")

    embeddings = build_openai_embeddings(settings)

    assert embeddings.check_embedding_ctx_length is False
    assert embeddings.tiktoken_enabled is False


@pytest.mark.skipif(
    os.getenv("RUN_MILVUS_TESTS") != "1",
    reason="set RUN_MILVUS_TESTS=1 to run the Milvus integration test",
)
def test_indexes_and_searches_sample_documents_in_milvus() -> None:
    settings = Settings(
        openai_api_key="test-key",
        milvus_uri=os.getenv("MILVUS_URI", "http://localhost:19530"),
        milvus_collection=f"agent_rag_test_{uuid4().hex}",
    )
    embeddings = KeywordEmbeddings()

    try:
        index_result = index_paths(
            [
                SAMPLES_DIR / "handbook.md",
                SAMPLES_DIR / "faq.txt",
                SAMPLES_DIR / "sdk-guide.pdf",
            ],
            embeddings,
            settings,
            drop_old=True,
        )
        results = search_similar(
            "Which Python version does the SDK require?",
            embeddings,
            settings,
            top_k=1,
        )

        assert index_result.indexed_chunks == 7
        assert results[0].metadata["document_name"] == "sdk-guide.pdf"
        assert "Python 3.13" in results[0].content
    finally:
        drop_milvus_collection(settings)


@pytest.mark.skipif(
    os.getenv("RUN_MILVUS_TESTS") != "1",
    reason="set RUN_MILVUS_TESTS=1 to run the Milvus integration test",
)
def test_search_cli_can_read_existing_collection_in_fresh_process() -> None:
    settings = Settings(
        openai_api_key="test-key",
        milvus_uri=os.getenv("MILVUS_URI", "http://localhost:19530"),
        milvus_collection=f"agent_rag_test_{uuid4().hex}",
    )
    embeddings = KeywordEmbeddings()

    try:
        index_paths(
            [SAMPLES_DIR / "sdk-guide.pdf"],
            embeddings,
            settings,
            drop_old=True,
        )
        script = (
            "from app.config import Settings; "
            "from app.vector_store import search_similar; "
            "from tests.test_vector_store import KeywordEmbeddings; "
            f"settings = Settings(openai_api_key='test-key', milvus_uri='{settings.milvus_uri}', "
            f"milvus_collection='{settings.milvus_collection}'); "
            "results = search_similar('Which Python version does the SDK require?', "
            "KeywordEmbeddings(), settings, top_k=1); "
            "print(results[0].metadata['document_name'])"
        )

        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
        )

        assert completed.stdout.strip() == "sdk-guide.pdf"
    finally:
        drop_milvus_collection(settings)
