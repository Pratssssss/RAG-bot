from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re

from ragbot.document_loader import DocumentPage


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: dict[str, str | int]


def chunk_pages(
    pages: list[DocumentPage], chunk_size_words: int, overlap_words: int
) -> list[Chunk]:
    if overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be smaller than chunk_size_words")

    chunks: list[Chunk] = []
    for page in pages:
        paragraphs = [p.strip() for p in re.split(r"\n+", page.text) if p.strip()]
        current: list[str] = []
        current_count = 0
        chunk_index = 0

        for paragraph in paragraphs:
            words = paragraph.split()
            if current and current_count + len(words) > chunk_size_words:
                chunks.append(_build_chunk(page, current, chunk_index))
                chunk_index += 1
                current = _overlap_words(current, overlap_words)
                current_count = sum(len(part.split()) for part in current)

            current.append(paragraph)
            current_count += len(words)

        if current:
            chunks.append(_build_chunk(page, current, chunk_index))

    return chunks


def _overlap_words(parts: list[str], overlap_words: int) -> list[str]:
    if overlap_words <= 0:
        return []
    words = " ".join(parts).split()
    return [" ".join(words[-overlap_words:])] if words else []


def _build_chunk(page: DocumentPage, parts: list[str], chunk_index: int) -> Chunk:
    text = "\n".join(parts)
    locator = f"page {page.page}" if page.page is not None else page.section or "document"
    raw_id = f"{page.source}:{locator}:{chunk_index}:{text[:80]}"
    chunk_id = hashlib.sha1(raw_id.encode("utf-8")).hexdigest()
    metadata: dict[str, str | int] = {
        "source": page.source,
        "chunk": chunk_index,
        "locator": locator,
    }
    if page.page is not None:
        metadata["page"] = page.page
    if page.section is not None:
        metadata["section"] = page.section
    return Chunk(id=chunk_id, text=text, metadata=metadata)

