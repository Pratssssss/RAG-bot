from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from ragbot.chunking import Chunk
from ragbot.embeddings import LocalEmbedder, batched


class VectorStore:
    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset(self) -> None:
        name = self.collection.name
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self, chunks: list[Chunk], embedder: LocalEmbedder, batch_size: int
    ) -> None:
        texts = [chunk.text for chunk in chunks]
        for offset, text_batch in enumerate(batched(texts, batch_size)):
            start = offset * batch_size
            batch = chunks[start : start + len(text_batch)]
            embeddings = embedder.embed_documents(text_batch)
            self.collection.upsert(
                ids=[chunk.id for chunk in batch],
                documents=[chunk.text for chunk in batch],
                metadatas=[chunk.metadata for chunk in batch],
                embeddings=embeddings,
            )

    def query(self, question: str, embedder: LocalEmbedder, top_k: int) -> list[dict]:
        query_embedding = embedder.embed_query(question)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        matches: list[dict] = []
        for idx, document in enumerate(results["documents"][0]):
            metadata = results["metadatas"][0][idx]
            matches.append(
                {
                    "text": document,
                    "metadata": metadata,
                    "distance": results["distances"][0][idx],
                    "citation": format_citation(metadata),
                }
            )
        return matches


def format_citation(metadata: dict) -> str:
    source = metadata.get("source", "unknown source")
    locator = metadata.get("locator")
    return f"{source}, {locator}" if locator else str(source)
