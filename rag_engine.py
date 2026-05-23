from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import requests
import certifi

from database import Database, RetrievedChunk


@dataclass(frozen=True)
class RagConfig:
    db_path: str = "rag.sqlite3"
    embedding_backend: str = "sentence-transformers"  # "sentence-transformers" | "ollama"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_local_files_only: bool = False
    ollama_embed_model: str = "nomic-embed-text"
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    chunk_chars: int = 900
    chunk_overlap: int = 150
    top_k: int = 5


def _read_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _looks_like_text_file(path: str, max_probe_bytes: int = 4096) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(max_probe_bytes)
    except OSError:
        return False
    if not head:
        return False
    # Heuristic: NUL bytes usually indicate binary content.
    return b"\x00" not in head


def _iter_files(paths: Iterable[str]) -> list[str]:
    out: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for name in files:
                    out.append(os.path.join(root, name))
        else:
            out.append(p)
    return out


def chunk_text(text: str, max_chars: int, overlap: int) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf = ""

    def flush_buffer() -> None:
        nonlocal buf
        if buf.strip():
            chunks.append(buf.strip())
        buf = ""

    for para in paragraphs:
        if len(buf) + len(para) + 2 <= max_chars:
            buf = (buf + "\n\n" + para).strip()
            continue

        if buf:
            flush_buffer()

        if len(para) <= max_chars:
            chunks.append(para)
            continue

        start = 0
        step = max(1, max_chars - overlap)
        while start < len(para):
            chunk = para[start : start + max_chars].strip()
            if chunk:
                chunks.append(chunk)
            start += step

    flush_buffer()
    return chunks


class RagEngine:
    def __init__(self, config: RagConfig) -> None:
        self.config = config
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

        self.db = Database(config.db_path)
        self.db.init_schema()

        self.ollama_host = os.environ.get("OLLAMA_HOST", config.ollama_host).rstrip("/")
        self.ollama_model = os.environ.get("OLLAMA_MODEL", config.ollama_model)
        self.ollama_embed_model = os.environ.get("OLLAMA_EMBED_MODEL", config.ollama_embed_model)

        backend = (config.embedding_backend or "").strip().lower()
        if backend in ("ollama", "ollama-embeddings"):
            self._embed_backend = "ollama"
            self._embed_dim = None
            self._st_embedder = None
        else:
            self._embed_backend = "sentence-transformers"
            from sentence_transformers import SentenceTransformer  # lazy import

            self._st_embedder = SentenceTransformer(
                config.embedding_model,
                local_files_only=bool(config.embedding_local_files_only),
            )
            self._embed_dim = None

    def close(self) -> None:
        self.db.close()

    def _embed_ollama(self, texts: list[str]) -> np.ndarray:
        url = f"{self.ollama_host}/api/embeddings"
        vectors: list[np.ndarray] = []
        for t in texts:
            r = requests.post(url, json={"model": self.ollama_embed_model, "prompt": t}, timeout=120)
            r.raise_for_status()
            data = r.json()
            vec = np.asarray(data.get("embedding", []), dtype=np.float32)
            if vec.size == 0:
                raise RuntimeError("Ollama embeddings returned empty vector")
            vectors.append(vec)

        mat = np.vstack(vectors).astype(np.float32, copy=False)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return mat / norms

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._embed_backend == "ollama":
            return self._embed_ollama(texts)
        embs = self._st_embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(embs, dtype=np.float32)

    def ingest_paths(self, paths: Iterable[str], *, verbose: bool = False) -> int:
        files = _iter_files(paths)
        ingested = 0
        for path in files:
            if not os.path.isfile(path):
                continue
            if not _looks_like_text_file(path):
                if verbose:
                    print(f"skip (binary/empty): {path}")
                continue
            text = _read_text_file(path)
            count = self.ingest_text(source=os.path.abspath(path), text=text)
            if count:
                ingested += 1
                if verbose:
                    print(f"ingest: {path} ({count} chunk(s))")
            else:
                if verbose:
                    print(f"skip (no chunks): {path}")
        return ingested

    def ingest_text(self, source: str, text: str) -> int:
        chunks = chunk_text(text, max_chars=self.config.chunk_chars, overlap=self.config.chunk_overlap)
        if not chunks:
            return 0
        embs = self.embed(chunks)

        doc_id = self.db.upsert_document(source)
        self.db.delete_document_chunks(doc_id)
        self.db.insert_chunks(doc_id, chunks, embs)
        return len(chunks)

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievedChunk]:
        q_emb = self.embed([query])[0]
        return self.db.similarity_search(q_emb, top_k=top_k or self.config.top_k)

    def _format_context(self, chunks: list[RetrievedChunk]) -> str:
        parts: list[str] = []
        for c in chunks:
            parts.append(f"[{c.source} | chunk {c.chunk_index} | score {c.score:.3f}]\n{c.text}")
        return "\n\n---\n\n".join(parts)

    def ask(self, question: str) -> dict:
        chunks = self.retrieve(question, top_k=self.config.top_k)
        context = self._format_context(chunks)

        system = (
            "You are a helpful assistant. Answer using the provided context. "
            "If the context does not contain the answer, say you don't know and ask what to ingest."
        )
        user = f"Context:\n{context}\n\nQuestion:\n{question}"

        url = f"{self.ollama_host}/api/chat"
        payload = {
            "model": self.ollama_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
        }
        r = requests.post(url, json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()

        return {
            "answer": (data.get("message") or {}).get("content", ""),
            "model": self.ollama_model,
            "chunks": chunks,
        }
