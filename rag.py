"""RAG pipeline: extract text from uploads, chunk it, embed with Gemini, index in ChromaDB, retrieve."""
import os
import re
import time
import uuid
from pathlib import Path

import chromadb
import docx2txt
from chromadb.config import Settings
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt", ".md", ".py", ".csv"}

# Embeddings come from the Gemini API (free tier): nothing to download, fast to start.
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = 768
_ai = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

_client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
_collection = _client.get_or_create_collection(
    name="documents_gemini",
    embedding_function=None,  # we pass the vectors ourselves
    metadata={"hnsw:space": "cosine"},
)


def embed(texts: list[str], task: str) -> list[list[float]]:
    """task: 'RETRIEVAL_DOCUMENT' when indexing, 'RETRIEVAL_QUERY' when searching."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), 50):
        batch = texts[i : i + 50]
        for attempt in range(5):
            try:
                res = _ai.models.embed_content(
                    model=EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task, output_dimensionality=EMBED_DIM),
                )
                vectors += [e.values for e in res.embeddings]
                break
            except Exception as exc:
                limited = "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)
                if attempt == 4 or not limited:
                    raise
                time.sleep(5 * (attempt + 1))  # free-tier rate limit: wait and retry
    return vectors


# ── Extraction ───────────────────────────────────────────────────
def extract_text(file_path: str | Path) -> str:
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    if suffix == ".docx":
        return docx2txt.process(str(path))

    if suffix in [".txt", ".md", ".py", ".csv"]:
        return path.read_text(encoding="utf-8", errors="ignore")

    raise ValueError("Unsupported file type. Upload PDF, DOCX, TXT, MD, PY, or CSV.")


# ── Chunking ─────────────────────────────────────────────────────
def chunk_text(text: str, size: int = 1500, overlap: int = 200) -> list[str]:
    """Sliding window that prefers to cut at line breaks, then spaces."""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind("\n", start + size // 2, end)
            if cut == -1:
                cut = text.rfind(" ", start + size // 2, end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


# ── Indexing ─────────────────────────────────────────────────────
def ingest_document(file_path: str | Path, thread_id: str, display_name: str | None = None) -> int:
    """Index a file for one chat. Returns the number of chunks stored."""
    name = display_name or Path(file_path).name
    chunks = chunk_text(extract_text(file_path))
    if not chunks:
        raise ValueError("No readable text found in this file (scanned PDFs need OCR first).")

    vectors = embed(chunks, "RETRIEVAL_DOCUMENT")
    for i in range(0, len(chunks), 64):
        batch = chunks[i : i + 64]
        _collection.add(
            ids=[uuid.uuid4().hex for _ in batch],
            documents=batch,
            embeddings=vectors[i : i + 64],
            metadatas=[{"thread_id": thread_id, "source": name, "chunk": i + j} for j in range(len(batch))],
        )
    return len(chunks)


def delete_thread_documents(thread_id: str) -> None:
    _collection.delete(where={"thread_id": thread_id})


# ── Retrieval ────────────────────────────────────────────────────
def retrieve_from_rag(query: str, thread_id: str, k: int = 4) -> str:
    """Return the k most relevant chunks from this chat's documents, formatted for the LLM."""
    result = _collection.query(
        query_embeddings=embed([query], "RETRIEVAL_QUERY"), n_results=k, where={"thread_id": thread_id}
    )
    docs = result["documents"][0] if result["documents"] else []
    metas = result["metadatas"][0] if result["metadatas"] else []
    if not docs:
        return "No uploaded documents were found in this chat."
    return "\n\n".join(f"[Source: {m['source']} · chunk {m['chunk']}]\n{d}" for d, m in zip(docs, metas))