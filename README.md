# Document Q&A RAG Bot

This project is a command-line Retrieval-Augmented Generation bot that answers questions from a local document collection and shows the source chunks used for each answer. It ingests PDF, TXT, Markdown, and DOCX files, chunks them with overlap, embeds them in batches, persists the vectors in ChromaDB, retrieves relevant context, and generates grounded answers with citations.

## Tech Stack

- Python 3.11+
- ChromaDB 0.5.23 for persistent vector storage
- sentence-transformers 3.3.1 with `sentence-transformers/all-MiniLM-L6-v2` for local embeddings
- pypdf 5.1.0 for PDF extraction
- python-docx 1.1.2 for DOCX extraction
- Ollama local chat models by default, or OpenAI 1.58.1 as an optional hosted LLM provider
- python-dotenv 1.0.1 for environment variables
- requests 2.32.3 and tqdm 4.67.1

## Architecture Overview

1. Document ingestion: `ragbot/document_loader.py` scans `data/` and extracts text from PDF, TXT, MD, and DOCX files.
2. Chunking: `ragbot/chunking.py` splits extracted pages or sections into overlapping paragraph-aware word chunks.
3. Embedding: `ragbot/embeddings.py` embeds chunk batches with SentenceTransformers.
4. Vector storage: `ragbot/vector_store.py` persists vectors and metadata in ChromaDB under `vector_db/`.
5. Retrieval: `chat.py` embeds the user question and retrieves the configurable top-k nearest chunks.
6. Generation: `ragbot/llm.py` sends the retrieved context to Ollama or OpenAI and instructs the model to answer only from provided evidence.

## Chunking Strategy

The bot uses paragraph-aware fixed-size word chunks. The default chunk size is 220 words with a 45-word overlap. This keeps chunks large enough to preserve local context while limiting prompt size, and the overlap reduces the chance that a useful sentence is split away from its supporting paragraph.

Each chunk stores source metadata: filename, page number for PDFs, section label for text-like files, and chunk index.

## Embedding Model and Vector Database

The default embedding model is `sentence-transformers/all-MiniLM-L6-v2` because it is small, fast, and can run locally without an API key. Embeddings are normalized and added to ChromaDB in batches, not one chunk at a time.

ChromaDB is used because it is easy to run locally, persists to disk, and supports metadata storage alongside vectors. Indexing and querying are separate commands so the bot does not rebuild the index on every question.

## Setup

```bash
git clone <your-repo-url>
cd RAG-bot
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

For local generation, install Ollama and pull a chat model:

```bash
ollama pull llama3.1
```

Then index the documents:

```bash
python index.py --reset
```

Start the interactive bot:

```bash
python chat.py --top-k 4
```

Type `exit` or `quit` to stop.

## Environment Variables

Create a `.env` file from `.env.example`.

- `MODEL_PROVIDER`: `ollama` or `openai`
- `OLLAMA_BASE_URL`: default `http://localhost:11434`
- `OLLAMA_MODEL`: default `llama3.1`
- `OPENAI_API_KEY`: required only when `MODEL_PROVIDER=openai`
- `OPENAI_MODEL`: default `gpt-4o-mini`
- `EMBEDDING_MODEL`: default `sentence-transformers/all-MiniLM-L6-v2`
- `RAG_DATA_DIR`: default `data`
- `RAG_PERSIST_DIR`: default `vector_db`
- `TOP_K`: default `4`
- `CHUNK_SIZE_WORDS`: default `220`
- `CHUNK_OVERLAP_WORDS`: default `45`

Never commit real API keys.

## Example Queries

- What are the main components of a practical AI governance program?
- How can cities reduce heat risk during climate-related emergencies?
- What remote work practices reduce ambiguity in distributed teams?
- Why is transit frequency important for urban mobility?
- How should a document Q&A system defend against prompt injection?
- What does the collection say about medieval shipbuilding techniques? The expected behavior is a refusal because the documents do not contain that topic.

## Screen Recording Checklist

Show the project folder, then run:

```bash
python index.py --reset
python chat.py --top-k 4
```

Ask at least five questions spanning multiple documents, show answers and source chunks, ask one unanswerable question, and briefly explain why this project uses paragraph-aware chunking and ChromaDB persistence.

## Known Limitations

- PDF extraction quality depends on the source PDF text layer. Scanned image PDFs need OCR, which is not included.
- The local embedding model is efficient but less powerful than larger commercial embedding models.
- The bot relies on the selected LLM to follow grounding instructions; retrieved source chunks are displayed so answers can be checked.
- Access control is not implemented. In a production RAG system, retrieval should enforce user permissions before context is sent to the model.
