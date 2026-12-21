# Contributing

## Development

Use Python 3.12 and the committed `uv.lock`:

```powershell
uv sync --locked
uv run python -m unittest discover -s tests
uv run python -m evaluation.run_evaluation
```

The unit suite and dataset validation do not make provider calls. Live answer
evaluation and retrieval ablations do use the configured embedding/chat provider
and may incur usage:

```powershell
uv run python -m evaluation.run_evaluation --run
uv run python -m evaluation.run_ablations
```

## Architecture

- `rag/config.py` validates application settings.
- `rag/parsing.py` extracts PDF text, tables, and OCR content.
- `rag/chunking.py` implements the four chunking strategies.
- `rag/retrieval.py` fuses ranked candidates and filters them using stored
  Qdrant similarity scores.
- `langgraph_rag_backend.py` composes retrieval, tools, persistence, and the
  LangGraph conversation graph.
- `api/main.py` exposes document, streaming chat, and health endpoints.
- `streamlit_rag_frontend.py` renders the UI and uses `api_client.py` when
  `RAG_API_URL` is configured.

Keep evaluation cases synthetic and safe to publish. Do not commit `.env`,
Streamlit secrets, local databases, Qdrant data, or live evaluation reports
containing private prompts or responses.
