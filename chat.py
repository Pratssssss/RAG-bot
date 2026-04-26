from __future__ import annotations

import argparse

from ragbot.config import Settings
from ragbot.embeddings import LocalEmbedder
from ragbot.llm import generate_answer
from ragbot.vector_store import VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions against indexed documents.")
    parser.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve")
    args = parser.parse_args()

    settings = Settings()
    top_k = args.top_k or settings.top_k
    embedder = LocalEmbedder(settings.embedding_model, settings.embedding_batch_size)
    store = VectorStore(settings.persist_dir, settings.collection_name)

    print("Document Q&A bot. Type 'exit' or 'quit' to stop.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        chunks = store.query(question, embedder, top_k)
        answer = generate_answer(question, chunks, settings)
        print("\nAnswer:")
        print(answer)
        print("\nSources used:")
        for idx, chunk in enumerate(chunks, start=1):
            preview = " ".join(chunk["text"].split())[:320]
            print(f"{idx}. {chunk['citation']} (distance={chunk['distance']:.4f})")
            print(f"   {preview}...")


if __name__ == "__main__":
    main()
