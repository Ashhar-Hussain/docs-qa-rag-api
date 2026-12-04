"""Turn uploaded files into LangChain documents and chunks."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

SUPPORTED = {".txt", ".md", ".pdf"}


def read_file(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{suffix}'. Use .txt, .md or .pdf.")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return data.decode("utf-8", errors="replace")


def clean_markdown(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)  # inline HTML
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # keep link text, drop URL
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_document(text: str, source: str, chunk_size: int = 900, chunk_overlap: int = 120) -> list[Document]:
    """Split by Markdown headings first (so a chunk keeps its section title), then by size."""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False
    )
    size_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    sections = header_splitter.split_text(clean_markdown(text)) or [Document(page_content=text)]
    chunks = size_splitter.split_documents(sections)
    out = []
    for i, chunk in enumerate(chunks):
        section = " > ".join(chunk.metadata[k] for k in ("h1", "h2", "h3") if k in chunk.metadata)
        digest = hashlib.sha1(f"{source}:{i}:{chunk.page_content}".encode()).hexdigest()[:16]
        out.append(
            Document(
                page_content=chunk.page_content,
                metadata={"source": source, "section": section, "chunk": i, "chunk_id": digest},
            )
        )
    return out
