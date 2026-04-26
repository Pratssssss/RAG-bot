from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from docx import Document as DocxDocument
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


@dataclass(frozen=True)
class DocumentPage:
    text: str
    source: str
    page: int | None = None
    section: str | None = None


def load_documents(data_dir: Path) -> list[DocumentPage]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    pages: list[DocumentPage] = []
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            pages.extend(load_document(path))

    if not pages:
        raise ValueError(f"No supported documents found in {data_dir}")
    return pages


def load_document(path: Path) -> list[DocumentPage]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    if suffix in {".txt", ".md"}:
        return _load_text(path)
    raise ValueError(f"Unsupported file type: {path}")


def _clean_text(text: str) -> str:
    lines = []
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if not line:
            continue
        if re.fullmatch(r"(page\s*)?\d+", line.lower()):
            continue
        lines.append(line)
    return "\n".join(lines)


def _load_pdf(path: Path) -> list[DocumentPage]:
    reader = PdfReader(str(path))
    pages: list[DocumentPage] = []
    for index, page in enumerate(reader.pages, start=1):
        text = _clean_text(page.extract_text() or "")
        if text:
            pages.append(DocumentPage(text=text, source=path.name, page=index))
    return pages


def _load_docx(path: Path) -> list[DocumentPage]:
    doc = DocxDocument(str(path))
    text = _clean_text("\n".join(p.text for p in doc.paragraphs))
    return [DocumentPage(text=text, source=path.name, section="document")] if text else []


def _load_text(path: Path) -> list[DocumentPage]:
    text = _clean_text(path.read_text(encoding="utf-8"))
    return [DocumentPage(text=text, source=path.name, section="document")] if text else []

