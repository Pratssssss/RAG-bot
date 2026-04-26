from __future__ import annotations

import os
import requests

from openai import OpenAI

from ragbot.config import Settings


SYSTEM_PROMPT = """You are a grounded document Q&A assistant.
Answer only from the provided context.
If the context does not contain enough evidence, say: "I don't know based on the provided documents."
Every factual paragraph must include a citation in square brackets using the provided source labels."""


def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    context_blocks = []
    for index, chunk in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"[Source {index}: {chunk['citation']}]\n{chunk['text']}"
        )
    context = "\n\n---\n\n".join(context_blocks)
    return f"""Context:
{context}

Question: {question}

Write a concise answer with citations. Do not use outside knowledge."""


def generate_answer(question: str, retrieved_chunks: list[dict], settings: Settings) -> str:
    if not retrieved_chunks:
        return "I don't know based on the provided documents."

    prompt = build_prompt(question, retrieved_chunks)
    if settings.model_provider == "openai":
        return _generate_openai(prompt, settings)
    if settings.model_provider == "ollama":
        return _generate_ollama(prompt, settings)
    raise ValueError(f"Unsupported MODEL_PROVIDER: {settings.model_provider}")


def _generate_openai(prompt: str, settings: Settings) -> str:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required when MODEL_PROVIDER=openai")
    client = OpenAI()
    response = client.chat.completions.create(
        model=settings.openai_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )
    return response.choices[0].message.content or ""


def _generate_ollama(prompt: str, settings: Settings) -> str:
    response = requests.post(
        f"{settings.ollama_base_url.rstrip('/')}/api/chat",
        json={
            "model": settings.ollama_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.1},
        },
        timeout=120,
    )
    response.raise_for_status()
    payload = response.json()
    return payload.get("message", {}).get("content", "")

