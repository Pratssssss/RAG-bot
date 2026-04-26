from __future__ import annotations

import argparse
from pathlib import Path

from ragbot.chunking import chunk_pages
from ragbot.config import Settings
from ragbot.document_loader import load_documents
from ragbot.embeddings import LocalEmbedder
from ragbot.vector_store import VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Index documents into ChromaDB.")
    parser.add_argument("--data-dir", default=None, help="Folder containing PDF/TXT/MD/DOCX files")
    parser.add_argument("--reset", action="store_true", help="Delete the existing vector collection first")
    args = parser.parse_args()

    settings = Settings()
    data_dir = settings.data_dir if args.data_dir is None else Path(args.data_dir)

    pages = load_documents(data_dir)
    chunks = chunk_pages(
        pages,
        chunk_size_words=settings.chunk_size_words,
        overlap_words=settings.chunk_overlap_words,
    )

    print(f"Loaded {len(pages)} document pages/sections from {data_dir}")
    print(f"Created {len(chunks)} chunks")

    embedder = LocalEmbedder(settings.embedding_model, settings.embedding_batch_size)
    store = VectorStore(settings.persist_dir, settings.collection_name)
    if args.reset:
        store.reset()
    store.add_chunks(chunks, embedder, settings.embedding_batch_size)
    print(f"Indexed chunks into {settings.persist_dir / settings.collection_name}")


if __name__ == "__main__":
    main()
