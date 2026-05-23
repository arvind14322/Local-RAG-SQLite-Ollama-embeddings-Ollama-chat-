# Local RAG (SQLite + Ollama embeddings + Ollama chat)

## Setup (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Ingest

```powershell
.\.venv\Scripts\python main.py --embedding-backend ollama --ollama-embed-model nomic-embed-text --ollama-model llama3.2:3b ingest path\to\file_or_dir
```

## Query (uses Ollama)

Make sure Ollama is running locally (default: `http://localhost:11434`) and you have a model pulled.

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2:3b
.\.venv\Scripts\python main.py --embedding-backend ollama --ollama-embed-model nomic-embed-text --ollama-model llama3.2:3b query "Your question here"
```

Override defaults:

- `OLLAMA_HOST` (e.g. `http://localhost:11434`)
- `OLLAMA_MODEL` (e.g. `llama3.1:8b`)
- `OLLAMA_EMBED_MODEL` (e.g. `nomic-embed-text`)

## Notes

- By default this README uses `--embedding-backend ollama` to avoid Hugging Face download/SSL issues.
- You can also use `--embedding-backend sentence-transformers` with `--embedding-model sentence-transformers/all-MiniLM-L6-v2` (first run downloads from Hugging Face).
- `rag.sqlite3` is local state and is ignored by git via `.gitignore`.
