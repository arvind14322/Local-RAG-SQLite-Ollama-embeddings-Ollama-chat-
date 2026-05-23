from __future__ import annotations

import argparse
import json
import sys

from rag_engine import RagConfig, RagEngine


def cmd_ingest(args: argparse.Namespace) -> int:
    cfg = RagConfig(
        db_path=args.db,
        embedding_backend=args.embedding_backend,
        embedding_model=args.embedding_model,
        embedding_local_files_only=args.embedding_local_files_only,
        ollama_embed_model=args.ollama_embed_model,
        ollama_host=args.ollama_host,
        ollama_model=args.ollama_model,
        chunk_chars=args.chunk_chars,
        chunk_overlap=args.chunk_overlap,
        top_k=args.top_k,
    )
    engine = RagEngine(cfg)
    try:
        ingested_docs = engine.ingest_paths(args.paths, verbose=bool(args.verbose))
        print(f"Ingested {ingested_docs} document(s) into {args.db}")
        return 0
    finally:
        engine.close()


def cmd_query(args: argparse.Namespace) -> int:
    cfg = RagConfig(
        db_path=args.db,
        embedding_backend=args.embedding_backend,
        embedding_model=args.embedding_model,
        embedding_local_files_only=args.embedding_local_files_only,
        ollama_embed_model=args.ollama_embed_model,
        ollama_host=args.ollama_host,
        ollama_model=args.ollama_model,
        chunk_chars=args.chunk_chars,
        chunk_overlap=args.chunk_overlap,
        top_k=args.top_k,
    )
    engine = RagEngine(cfg)
    try:
        result = engine.ask(args.question)
        if args.json:
            payload = {
                "answer": result["answer"],
                "model": result["model"],
                "chunks": [
                    {
                        "source": c.source,
                        "chunk_index": c.chunk_index,
                        "score": c.score,
                        "text": c.text,
                    }
                    for c in result["chunks"]
                ],
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(result["answer"].strip())
        return 0
    finally:
        engine.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Local RAG (SQLite + sentence-transformers + Ollama)")
    p.add_argument("--db", default="rag.sqlite3", help="SQLite DB path (default: rag.sqlite3)")
    p.add_argument(
        "--embedding-backend",
        default="sentence-transformers",
        choices=["sentence-transformers", "ollama"],
        help="Embedding backend",
    )
    p.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformers model id",
    )
    p.add_argument(
        "--embedding-local-files-only",
        action="store_true",
        help="Do not download embedding model; use local cache only",
    )
    p.add_argument("--ollama-host", default="http://localhost:11434", help="Ollama host URL")
    p.add_argument("--ollama-model", default="llama3.1:8b", help="Ollama model name/tag")
    p.add_argument("--ollama-embed-model", default="nomic-embed-text", help="Ollama embedding model name/tag")
    p.add_argument("--chunk-chars", type=int, default=900, help="Max chars per chunk")
    p.add_argument("--chunk-overlap", type=int, default=150, help="Chunk overlap chars")
    p.add_argument("--top-k", type=int, default=5, help="Top-k chunks to retrieve")
    p.add_argument("--verbose", action="store_true", help="Print ingest skip/ingest details")

    sub = p.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest files/directories")
    p_ingest.add_argument("paths", nargs="+", help="File(s) and/or directory(ies)")
    p_ingest.set_defaults(func=cmd_ingest)

    p_query = sub.add_parser("query", help="Query with RAG + Ollama")
    p_query.add_argument("question", help="Question to ask")
    p_query.add_argument("--json", action="store_true", help="Emit JSON with sources")
    p_query.set_defaults(func=cmd_query)

    return p


def main(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
