"""解析本地知识库文档并生成稳定 chunk。

边界止于文档读取、文本抽取和切块，不负责 embedding、向量入库或问答。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pypdf import PdfReader

DocumentType = Literal["markdown", "text", "pdf"]

SUPPORTED_EXTENSIONS: dict[str, DocumentType] = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
    ".pdf": "pdf",
}


class DocumentSegment(BaseModel):
    """表示从原始文档中提取出的可切块文本段落或 PDF 页面。"""

    source_path: str
    document_name: str
    source_type: DocumentType
    content: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    paragraph_index: int | None = Field(default=None, ge=1)


class DocumentChunk(BaseModel):
    """表示可进入 embedding 和向量检索流程的最小文本片段。"""

    source_path: str
    document_name: str
    source_type: DocumentType
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    paragraph_index: int | None = Field(default=None, ge=1)


def detect_document_type(path: Path) -> DocumentType:
    """根据文件扩展名识别支持的知识库文档类型。"""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported document type '{suffix}'. Supported: {supported}"
        )
    return SUPPORTED_EXTENSIONS[suffix]


def load_document_segments(path: Path) -> list[DocumentSegment]:
    """读取单个文档并输出带来源 metadata 的文本段。"""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    source_type = detect_document_type(path)
    if source_type == "pdf":
        return _load_pdf_segments(path, source_type)
    return _load_text_segments(path, source_type)


def chunk_document(
    path: Path,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[DocumentChunk]:
    """将单个文档解析并切成带稳定序号和来源 metadata 的 chunk。"""
    _validate_chunk_settings(chunk_size, chunk_overlap)
    chunks: list[DocumentChunk] = []

    for segment in load_document_segments(path):
        for content in split_text(segment.content, chunk_size, chunk_overlap):
            chunks.append(
                DocumentChunk(
                    source_path=segment.source_path,
                    document_name=segment.document_name,
                    source_type=segment.source_type,
                    chunk_index=len(chunks),
                    content=content,
                    page_number=segment.page_number,
                    paragraph_index=segment.paragraph_index,
                )
            )

    return chunks


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """按固定窗口和重叠策略切分文本，并尽量保持断点处于自然边界。"""
    _validate_chunk_settings(chunk_size, chunk_overlap)
    normalized = _normalize_text_block(text)
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = _find_chunk_end(normalized, start, chunk_size, chunk_overlap)
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(normalized):
            break
        start = _find_next_chunk_start(normalized, start, end, chunk_overlap)

    return chunks


def _load_text_segments(path: Path, source_type: DocumentType) -> list[DocumentSegment]:
    """按空行将 Markdown/TXT 拆成段落，保留段落序号用于引用来源。"""
    text = path.read_text(encoding="utf-8")
    paragraphs = _split_paragraphs(text)
    return [
        DocumentSegment(
            source_path=str(path),
            document_name=path.name,
            source_type=source_type,
            content=paragraph,
            paragraph_index=index,
        )
        for index, paragraph in enumerate(paragraphs, start=1)
    ]


def _load_pdf_segments(path: Path, source_type: DocumentType) -> list[DocumentSegment]:
    """从可提取文本的 PDF 中按页抽取内容，扫描版 OCR 不在当前边界内。"""
    reader = PdfReader(str(path))
    segments: list[DocumentSegment] = []

    for index, page in enumerate(reader.pages, start=1):
        text = _normalize_text_block(page.extract_text() or "")
        if not text:
            continue
        segments.append(
            DocumentSegment(
                source_path=str(path),
                document_name=path.name,
                source_type=source_type,
                content=text,
                page_number=index,
            )
        )

    return segments


def _split_paragraphs(text: str) -> list[str]:
    """将文本按空行拆成段落，同时兼容不同操作系统换行符。"""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n+", normalized)
    return [
        _normalize_text_block(block) for block in blocks if _normalize_text_block(block)
    ]


def _normalize_text_block(text: str) -> str:
    """清理段落内部空白行和行首尾空白，保留有意义的换行。"""
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _find_chunk_end(text: str, start: int, chunk_size: int, chunk_overlap: int) -> int:
    """寻找当前 chunk 的结束位置，优先选择换行、句号或空格等自然边界。"""
    max_end = min(start + chunk_size, len(text))
    if max_end == len(text):
        return max_end

    window = text[start:max_end]
    min_break = max(1, chunk_overlap + 1, int(chunk_size * 0.6))
    for delimiter in ("\n", ". ", " "):
        index = window.rfind(delimiter)
        if index >= min_break:
            return start + index + len(delimiter)

    return max_end


def _find_next_chunk_start(
    text: str, previous_start: int, previous_end: int, chunk_overlap: int
) -> int:
    """计算下一段起点，保留重叠语义并避免从单词中间开始。"""
    next_start = max(previous_start + 1, previous_end - chunk_overlap)
    while (
        next_start < len(text)
        and next_start > 0
        and text[next_start].isalnum()
        and text[next_start - 1].isalnum()
    ):
        next_start += 1
    while next_start < len(text) and text[next_start].isspace():
        next_start += 1
    return next_start


def _validate_chunk_settings(chunk_size: int, chunk_overlap: int) -> None:
    """校验切块参数，防止无效窗口导致空 chunk 或死循环。"""
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be greater than or equal to 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")


def main() -> None:
    """文档解析 CLI 入口，将输入文件的 chunk 以 JSON 打印到标准输出。"""
    parser = argparse.ArgumentParser(
        description="Parse documents and print chunks as JSON."
    )
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=120)
    args = parser.parse_args()

    chunks: list[DocumentChunk] = []
    for path in args.paths:
        chunks.extend(
            chunk_document(
                path,
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap,
            )
        )

    print(
        json.dumps(
            [chunk.model_dump() for chunk in chunks], ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
