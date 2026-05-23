from __future__ import annotations

import os
import tempfile

from rag_engine import RagConfig, RagEngine


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        db_path = os.path.join(td, "rag.sqlite3")
        cfg = RagConfig(db_path=db_path, embedding_backend="ollama", ollama_embed_model="nomic-embed-text")
        try:
            engine = RagEngine(cfg)
        except Exception as e:
            print("ERROR: could not initialize embedding model.")
            print("This usually means the model isn't cached yet, or HTTPS/certificates are blocking downloads.")
            print(f"Details: {e}")
            return 2

        try:
            engine.ingest_text(
                source="sample",
                text=(
                    "OpenAI Codex CLI is a terminal-based coding assistant.\n\n"
                    "SQLite is a lightweight embedded database.\n\n"
                    "RAG stands for Retrieval-Augmented Generation."
                ),
            )
            chunks = engine.retrieve("What does RAG stand for?", top_k=3)
            assert chunks, "No retrieved chunks"
            assert any("Retrieval-Augmented Generation" in c.text for c in chunks), "Expected chunk not retrieved"
            print("OK: retrieval smoke test passed")
            return 0
        finally:
            engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
