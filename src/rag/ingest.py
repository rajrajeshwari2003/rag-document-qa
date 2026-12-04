"""Load user documents (PDF, DOCX-free plain formats) and split them into overlapping chunks."""
from __future__ import annotations

import io
import re

from .retriever import Chunk


def read_file(name: str, data: bytes) -> list[tuple[str, str]]:
    """Return (location label, text) pairs. PDFs keep page numbers for citations."""
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return [(f"{name} p.{i + 1}", page.extract_text() or "") for i, page in enumerate(reader.pages)]
    return [(name, data.decode("utf-8", errors="ignore"))]


def split_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    """Split on paragraph, then sentence boundaries; keep chunks near `size` characters."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []
    pieces = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    sentences: list[str] = []
    for p in pieces:
        if len(p) <= size:
            sentences.append(p)
        else:
            sentences.extend(s for s in re.split(r"(?<=[.!?])\s+", p) if s)

    chunks, current = [], ""
    for s in sentences:
        if current and len(current) + len(s) + 1 > size:
            chunks.append(current)
            current = current[-overlap:] + " " + s if overlap else s
        else:
            current = f"{current} {s}".strip()
        while len(current) > size * 1.5:  # very long sentence without punctuation
            chunks.append(current[:size])
            current = current[size - overlap:]
    if current:
        chunks.append(current)
    return chunks


def chunk_documents(files: list[tuple[str, bytes]], size: int = 900, overlap: int = 150) -> list[Chunk]:
    out: list[Chunk] = []
    for name, data in files:
        for location, text in read_file(name, data):
            for j, piece in enumerate(split_text(text, size, overlap)):
                out.append(Chunk(id=f"{location}#{j}", text=piece, source=location))
    return out
