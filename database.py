from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np


def _now_unix() -> int:
    return int(time.time())


def embedding_to_blob(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype=np.float32)
    return arr.tobytes()


def blob_to_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def cosine_sim_blob(a_blob: bytes, b_blob: bytes) -> float:
    a = blob_to_embedding(a_blob)
    b = blob_to_embedding(b_blob)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    document_id: int
    source: str
    chunk_index: int
    text: str
    score: float


class Database:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)) or ".", exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.create_function("cosine_sim", 2, cosine_sim_blob, deterministic=True)

    def close(self) -> None:
        self.conn.close()

    def init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              source TEXT NOT NULL,
              created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
              chunk_index INTEGER NOT NULL,
              text TEXT NOT NULL,
              embedding BLOB NOT NULL,
              created_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
            """
        )
        self.conn.commit()

    def upsert_document(self, source: str) -> int:
        row = self.conn.execute("SELECT id FROM documents WHERE source = ? LIMIT 1", (source,)).fetchone()
        if row:
            return int(row["id"])
        cur = self.conn.execute(
            "INSERT INTO documents(source, created_at) VALUES (?, ?)",
            (source, _now_unix()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def delete_document_chunks(self, document_id: int) -> None:
        self.conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        self.conn.commit()

    def insert_chunks(
        self,
        document_id: int,
        chunks: Iterable[str],
        embeddings: np.ndarray,
    ) -> None:
        created_at = _now_unix()
        rows = []
        for i, text in enumerate(chunks):
            rows.append((document_id, i, text, embedding_to_blob(embeddings[i]), created_at))
        self.conn.executemany(
            "INSERT INTO chunks(document_id, chunk_index, text, embedding, created_at) VALUES (?, ?, ?, ?, ?)",
            rows,
        )
        self.conn.commit()

    def similarity_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        where_document_id: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        query_blob = embedding_to_blob(query_embedding)
        if where_document_id is None:
            sql = """
                SELECT
                  c.id AS chunk_id,
                  c.document_id AS document_id,
                  d.source AS source,
                  c.chunk_index AS chunk_index,
                  c.text AS text,
                  cosine_sim(c.embedding, ?) AS score
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                ORDER BY score DESC
                LIMIT ?
            """
            params = (query_blob, top_k)
        else:
            sql = """
                SELECT
                  c.id AS chunk_id,
                  c.document_id AS document_id,
                  d.source AS source,
                  c.chunk_index AS chunk_index,
                  c.text AS text,
                  cosine_sim(c.embedding, ?) AS score
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.document_id = ?
                ORDER BY score DESC
                LIMIT ?
            """
            params = (query_blob, where_document_id, top_k)

        out: list[RetrievedChunk] = []
        for r in self.conn.execute(sql, params).fetchall():
            out.append(
                RetrievedChunk(
                    chunk_id=int(r["chunk_id"]),
                    document_id=int(r["document_id"]),
                    source=str(r["source"]),
                    chunk_index=int(r["chunk_index"]),
                    text=str(r["text"]),
                    score=float(r["score"]),
                )
            )
        return out

