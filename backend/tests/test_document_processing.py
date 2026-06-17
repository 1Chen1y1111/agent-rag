"""验证文档解析与切块行为，覆盖当前支持格式和关键边界条件。"""

from pathlib import Path

import pytest

from app.document_processing import chunk_document, load_document_segments, split_text

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "samples" / "knowledge"


def test_loads_markdown_paragraphs() -> None:
    segments = load_document_segments(SAMPLES_DIR / "handbook.md")

    assert [segment.paragraph_index for segment in segments] == [1, 2, 3]
    assert segments[0].source_type == "markdown"
    assert "retrieval augmented generation" in segments[1].content


def test_loads_text_paragraphs() -> None:
    segments = load_document_segments(SAMPLES_DIR / "faq.txt")

    assert len(segments) == 3
    assert segments[0].source_type == "text"
    assert segments[1].paragraph_index == 2
    assert "SSE events" in segments[1].content


def test_loads_pdf_pages() -> None:
    segments = load_document_segments(SAMPLES_DIR / "sdk-guide.pdf")

    assert len(segments) == 1
    assert segments[0].source_type == "pdf"
    assert segments[0].page_number == 1
    assert "SDK version requires Python 3.13" in segments[0].content


def test_chunks_document_with_stable_metadata() -> None:
    chunks = chunk_document(
        SAMPLES_DIR / "handbook.md",
        chunk_size=80,
        chunk_overlap=20,
    )

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert chunks[0].document_name == "handbook.md"
    assert chunks[0].paragraph_index == 1
    assert all(chunk.content for chunk in chunks)


def test_split_text_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="chunk_overlap must be smaller than chunk_size"):
        split_text("hello", chunk_size=10, chunk_overlap=10)


def test_unsupported_document_type(tmp_path: Path) -> None:
    unsupported = tmp_path / "notes.docx"
    unsupported.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported document type"):
        load_document_segments(unsupported)
