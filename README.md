# Agentic RAG PDF Chatbot

[![Tests](https://github.com/nileshrajpoot-2003/rag-project/actions/workflows/tests.yml/badge.svg)](https://github.com/nileshrajpoot-2003/rag-project/actions/workflows/tests.yml)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://nilesh-rag-pdf-chatbot.streamlit.app/)

An agentic PDF assistant that parses and indexes documents, retrieves evidence
with Qdrant and BM25, and streams citation-grounded answers through a LangGraph
workflow. The Streamlit workspace can run locally or use a private FastAPI
service backed by persistent Qdrant storage.

![RAG workspace answering a question about a PDF, with page citations](docs/images/rag_chat.png)

**🚀 Live demo: [nilesh-rag-pdf-chatbot.streamlit.app](https://nilesh-rag-pdf-chatbot.streamlit.app/)**
Upload a PDF, click **Index PDF(s)**, and ask questions. The demo is free and public: don't upload
private documents, sessions are isolated and cleared on restart, and the free host may take a
minute to wake up after idle time.

## Demo

▶️ **[Watch the 70-second demo video](docs/demo/rag_chatbot_demo.mp4)**: upload a PDF, index it, and ask questions.

| Index a PDF | Inspect the retrieved sources |
| --- | --- |
| ![PDF indexed: 1 document, 15 pages, 56 chunks](docs/images/rag_indexed.png) | ![Sources and retrieved passages with page numbers](docs/images/rag_sources.png) |

The demo uses the public paper *Attention Is All You Need* (arXiv:1706.03762). Answers cite the
file and page, and the sidebar shows live request, latency, and tool-success metrics. Embeddings
run locally; only the chat model call leaves the machine.

## Architecture

```mermaid
flowchart LR
    Browser[Browser] --> UI[Streamlit UI]
    UI -->|SSE chat, upload, and delete| API[FastAPI]
    API --> Graph[LangGraph assistant]
    Graph --> Tools[Document, web, and memory tools]
    Tools --> Retrieval[Vector, BM25, and rank fusion]
    Retrieval --> Qdrant[(Qdrant server)]
    API --> SQLite[(SQLite checkpoint and metrics)]
    UI -.->|document listing and metrics| Qdrant
    UI -.->|conversation and metrics reads| SQLite
    API --> Parse[Text, table, and OCR parsing]
    Parse --> Chunk[Four chunking strategies]
    Chunk --> Embed[Local BGE embeddings]
    Embed --> Qdrant
```

Assistant control flow (`chatbot.get_graph().draw_mermaid()`):

```mermaid
graph TD
    __start__([__start__]) --> validate_input
    validate_input -->|continue| classify_query
    validate_input -->|end| __end__([__end__])
    classify_query --> chat_node
    chat_node -.->|tool call| tools
    chat_node -.->|answer| __end__
    tools --> validate_tool_results
    validate_tool_results --> chat_node
```

## Evaluation snapshot

**Retrieval benchmark on a real paper.** `python -m evaluation.run_pdf_benchmark` indexes the
15-page paper *Attention Is All You Need* and asks 14 factual questions
([`evaluation/pdf_cases.jsonl`](evaluation/pdf_cases.jsonl)). The correct pages are found
automatically by locating each question's evidence sentence in the PDF text, so nothing is
hand-labelled. It is retrieval-only and free: it uses local `BAAI/bge-small-en-v1.5`
embeddings and makes no chat-model calls. Each cell is **hit@1 / MRR**:

| Chunking strategy | Vector-only | BM25-only | Hybrid (RRF) |
| --- | --- | --- | --- |
| Recursive | 0.64 / 0.78 | 0.86 / 0.93 | **0.86 / 0.90** |
| Semantic | 0.93 / 0.94 | 0.71 / 0.77 | **0.79 / 0.84** |
| Section-aware (default) | 0.71 / 0.83 | 0.86 / 0.93 | **0.86 / 0.90** |
| Parent-child | 0.86 / 0.93 | 0.86 / 0.93 | **0.93 / 0.96** |

- In the default setup (section-aware + hybrid) the correct page is the **top result for
  86%** of questions and **within the top 5 for 100%**
  (MRR 0.90).
- Hybrid helps most with recursive, section-aware and parent-child chunks. With very small
  sentence-level *semantic* chunks (991 chunks), BM25 adds noise and vector-only is better.
- Fourteen questions on one document is a small sample, so differences of one or two questions
  are not conclusive. Treat this as a sanity check and a regression harness, not a leaderboard.

**Other checks.** The bundled dataset has **39 cases** (24 page-grounded) and passes validation.
The built-in 4-page ablation corpus is too small to separate strategies, since the top 5 results
cover the whole document, so its numbers are not reported here. Answer-level scores
(tool selection, citation accuracy, Ragas) have not been measured.

## Setup

1. Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY` (a free key is enough). It is
   used for chat answers only; embeddings run locally and need no key.
2. Install `uv`, create a virtual environment, and install the locked dependencies:

   ```powershell
   python -m pip install uv
   uv sync --locked
   ```

3. Run the app:

   ```powershell
   uv run streamlit run streamlit_rag_frontend.py
   ```

Local Streamlit runs do not require sign-in by default and should stay bound to
localhost. For a Google-authenticated Docker deployment, see
[Docker deployment](#docker-deployment).

For a direct FastAPI development server, set a private `RAG_API_TOKEN`, then run
`uv run uvicorn api.main:app --reload`. It listens on port 8000 by default;
`GET /health`, `POST /documents`, and streaming `POST /chat` are available.
Set `RAG_API_URL` in the Streamlit process to route chat, upload, and delete
requests through this API. The UI still reads conversation and metrics data
from the shared SQLite database and lists documents from Qdrant.

Scanned PDFs use PyMuPDF's Tesseract OCR integration. Install Tesseract OCR and
make sure `tesseract.exe` is on `PATH`; set `RAG_OCR_LANGUAGE` to an installed
Tesseract language code when needed. Text PDFs do not require Tesseract.

## Docker deployment

Docker Compose runs Streamlit, a private FastAPI service, and a Qdrant server.
The UI publishes on `127.0.0.1:8502` only; put it behind an HTTPS reverse proxy
for remote access, with WebSocket proxying enabled. The API and Qdrant ports are
not published to the host. SQLite checkpoint and metrics data is stored in the
shared `rag-data` volume, while Qdrant uses its own persistent volume.

1. Copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and generate a
   unique `RAG_API_TOKEN` (for example,
   `python -c "import secrets; print(secrets.token_urlsafe(32))"`). Keep `.env`
   on the host; it is excluded from the Docker build.
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`. Create a
   Google OAuth web client and set its client ID and secret. Set `redirect_uri`
   to `https://YOUR_DOMAIN/oauth2callback`, register that exact URI with Google,
   and replace `cookie_secret` with a randomly generated secret of at least 32
   characters. The secrets file is ignored by Git and mounted read-only.
3. Start the app with `docker compose up --build -d`.

The named volumes survive container restarts and `docker compose down`;
`docker compose down -v` deletes them. Back up both volumes regularly. This
Compose deployment is single-host: do not scale the API or UI replicas against
the shared SQLite database. Use a server database/checkpointer before scaling
across hosts.

## Free public demo (Streamlit Community Cloud)

The repo is ready to deploy on [Streamlit Community Cloud](https://share.streamlit.io) at no cost:

1. Sign in with GitHub and choose **Create app** → this repository, branch `main`,
   main file `streamlit_rag_frontend.py`.
2. Under **Advanced settings**, pick **Python 3.12** and paste the secrets from
   [`deploy/streamlit-cloud/secrets.example.toml`](deploy/streamlit-cloud/secrets.example.toml)
   (use a dedicated, revocable OpenRouter key).
3. Deploy. `requirements.txt` installs the Python packages and `packages.txt` installs Tesseract for OCR.

`RAG_DEMO_MODE=true` gives every visitor an isolated session, shows a privacy notice
and caps questions per session. The cloud filesystem is temporary, so uploaded PDFs and
chat history are cleared whenever the app restarts, and the first start downloads the
~130 MB embedding model. For a persistent multi-user deployment use Docker Compose below.

## RAG pipeline

- PyMuPDF validates PDFs, extracts page-level text and tables, detects likely
  headings, and invokes OCR for image-based pages. Heading detection is a
  font-size/boldness heuristic and can misclassify unusual layouts; verify
  section labels for complex PDFs.
- `RAG_CHUNK_STRATEGY` supports `recursive`, `semantic`, `section`, and
  `parent_child`. Semantic chunking embeds every sentence, which is fast with local embeddings.
- `RAG_RETRIEVAL_MODE` selects `vector_only`, `bm25_only`, or `hybrid` search.
- Embeddings run **locally** by default: `BAAI/bge-small-en-v1.5` (384 dimensions) through
  `fastembed` (ONNX, no PyTorch, no API key, about 130 MB downloaded on first use). Set
  `RAG_EMBEDDING_PROVIDER=openrouter` to use a hosted model instead; use a different
  `RAG_QDRANT_COLLECTION` when you switch, because vectors from different models must not mix.
- Qdrant persists document vectors and metadata in the local
  `RAG_QDRANT_PATH` directory (default: `qdrant_storage/`) or at the server
  configured by `RAG_QDRANT_URL`. FAISS was in-memory, so old uploaded PDFs
  need to be uploaded again once after upgrading. A separate collection is used
  for the new embedding model because vectors from different models must not be
  mixed; previously indexed PDFs need to be re-uploaded into it.
- Each vector is scoped by the authenticated Google account, conversation
  thread, and document.
  Semantic Qdrant search and BM25 keyword search use the same user/thread
  filter and are fused with Reciprocal Rank Fusion. Vector candidates keep the
  similarity scores already returned by Qdrant; there is no second-stage
  cross-encoder reranker. `RAG_RELEVANCE_THRESHOLD` filters vector-scored
  candidates, while BM25-only results use their ranked keyword scores.
- Parsing, chunking, and candidate fusion are separated into `rag/parsing.py`,
  `rag/chunking.py`, and `rag/retrieval.py`. `rag/config.py` validates
  configuration. Database and model clients are opened lazily, so importing
  the backend does not require credentials or create local storage.
- Answers grounded in uploaded files include source filenames and page
  citations. If no retrieved chunks meet the relevance threshold, the chatbot
  is instructed to say the document does not contain enough information.
- Multiple PDFs can be indexed in one chat, and individual PDFs can be removed
  from the sidebar. Re-uploading the same file to the same conversation reuses
  its stored vectors instead of generating embeddings again.
- Document summaries use map-reduce over all indexed chunks and preserve page
  labels instead of silently truncating the document to its first characters.
- The per-thread BM25 cache is size-bounded and expires after 15 minutes;
  filtered searches reuse per-document BM25 indexes rather than rebuilding
  them for each query.
- The single-agent graph exposes three tools: `rag_tool` handles document
  question answering, hybrid search, multi-PDF retrieval, summaries, comparisons,
  document listing, citations, and relevance filtering; `search_tool` searches
  DuckDuckGo and returns result titles, URLs, and snippets when the model is
  uncertain, needs current information, or the user requests external sources;
  `memory_tool` reads, saves, or forgets the user's response-style preference.
  The model answers general questions from its knowledge first. PDF-related
  questions use retrieval first; if the PDF lacks an answer, the model can use
  general knowledge and search only when needed, clearly distinguishing sources.
  If DuckDuckGo fails or returns no results, the chat continues without web
  results. The search tool does not fetch full web pages. Search queries are
  sent to DuckDuckGo, so do not include confidential information in general
  questions; uploaded PDF files are not sent to DuckDuckGo.
- The graph validates input and tool results, classifies document intent, retries
  transient model failures, and stops after `MAX_TOOL_ROUNDS`.
  Follow-up RAG queries are rewritten into standalone retrieval queries while
  preserving technical terms. Image messages sent through the graph require
  `OPENROUTER_VISION_MODEL`; the current Streamlit UI does not provide an image
  uploader, while scanned PDFs continue to use OCR.
- Automatic chat uses `OPENROUTER_RAG_MODEL` (defaulting to `OPENROUTER_MODEL`).
  Manual model choices are limited to configured model IDs. Query classification
  stays local and rule-based to avoid an extra model call.
- Chat requests have a configurable timeout and exponential retry for transient
  timeouts, connection failures, rate limits, and provider errors. If a
  compatible `OPENROUTER_FALLBACK_MODEL` different from the selected primary
  model is configured, it is used only after those retryable failures; invalid
  requests and authentication/model errors are surfaced without fallback.
  Vision requests use the separately configured
  `OPENROUTER_VISION_FALLBACK_MODEL`. Token usage is stored in the configured
  SQLite database and shown for the active conversation.

## Memory

- **Short-term memory:** LangGraph's SQLite checkpointer stores conversation
  messages and state in the configured SQLite database.
- **Long-term memory:** A `user_preferences` table in the configured SQLite
  database stores only the user's response-style preference, keyed by
  authenticated account ID. The assistant applies it as style guidance across
  chats. It is saved or forgotten only on
  an explicit request; secrets and credentials are rejected. The sidebar shows
  the saved preference and provides a Forget button.
- **Document memory:** Qdrant stores uploaded-document chunks and metadata,
  scoped by user and thread.

The local development run is single-user and unauthenticated. The Docker image
requires Google OIDC and uses the stable Google subject claim to isolate chat
checkpoints, documents, preferences, and usage metrics per account. Google
sign-in currently allows any Google account; restrict access at the reverse
proxy or add an account allowlist before offering a paid service broadly. OIDC
does not provide application-level rate limits or quotas. The Compose Qdrant
server supports independent API and UI processes, but the shared SQLite
database remains a single-host deployment constraint. Back up both persistent
volumes to preserve indexed documents, conversations, and preferences.

With the default local embeddings, indexing and retrieval keep PDF text on your machine
(`RAG_EMBEDDING_PROVIDER=openrouter` sends extracted text to the embedding API instead).
Questions and retrieved passages are sent to the configured OpenRouter chat
model. Web-search queries are sent to DuckDuckGo. LangSmith tracing is disabled
by default; if enabled, prompts, retrieved passages, and tool inputs/outputs
are sent to LangSmith. Review each provider's terms and retention settings
before uploading sensitive documents.

The relevance threshold and chunking settings are configurable because their
best values depend on the embedding model and the documents. The ablation
runner compares the four chunking strategies with vector-only, BM25-only, and
hybrid retrieval; see the evaluation snapshot above for measured results.

## Evaluation

The opt-in benchmark in `evaluation/test_cases.jsonl` contains 39 cases for
document QA, multi-chunk retrieval, unsupported questions, document operations,
ambiguity, malformed input, and adversarial prompts. It uses a synthetic four-page PDF and
a temporary Qdrant directory, so it does not change the app's documents or chat
history.

Validate the dataset without making API calls:

```powershell
uv run python -m evaluation.run_evaluation
```

Run the live benchmark (uses OpenRouter):

```powershell
uv run python -m evaluation.run_evaluation --run
```

Use `--limit 3` for a smaller live smoke test. The JSON report defaults to
`evaluation/results/latest.json` and includes tool-selection and argument
accuracy, expected tool outcomes, answer checks, tool-call counts, model retry
rate and fallback counts, page-based context precision/recall, and citation
accuracy. Retry-rate metrics count benchmark cases that needed at least one
model retry; tool execution failure rate counts failed tool results. The
adversarial case also reports secret-leak checks, and generated reports redact
API-key-shaped values.

Run the retrieval-only 4 × 3 chunking/retrieval ablation (24 page-grounded
questions; no answer-model or Ragas judge calls):

```powershell
uv run python -m evaluation.run_ablations
```

The report defaults to `evaluation/ablation_results.json`. The ablation needs no API key
with local embeddings, but its 4-page corpus is too small to be informative. For a meaningful
retrieval comparison use the real-document benchmark:

```powershell
uv run python -m evaluation.run_pdf_benchmark
```

It downloads the paper from arXiv, writes `evaluation/pdf_benchmark_results.json`, and is
free to run. The live answer benchmark (`--run`) still calls the chat model.

Ragas judge scores for faithfulness, answer relevancy, context precision, and
context recall are optional and make additional model calls:

```powershell
uv sync --locked --extra evaluation
uv run python -m evaluation.run_evaluation --run --ragas
```

Set `OPENROUTER_EVAL_MODEL` to choose the judge model; it defaults to the RAG
model setting. Live benchmark and Ragas runs may incur provider usage and are
intentionally not run by the regular unit-test suite.

## Observability

LangSmith tracing is **off by default** and takes three lines to enable. Create a free API key at
[smith.langchain.com](https://smith.langchain.com), then add this to `.env` and restart:

```text
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=agentic-rag-pdf-chatbot
```

Every chat turn becomes one trace named `chat_turn`, with child spans for each graph node, the
`rag_tool` call, the `search_documents` **retriever** span (query, retrieved chunks, latency)
and each LLM call (model, tokens, latency). Runs are tagged `agentic-rag` plus `streamlit` or
`fastapi`, and carry metadata for the embedding model, retrieval mode, chunking strategy,
environment, and a hashed thread ID. That makes it easy to filter traces and compare
configurations. `LANGSMITH_AGENT_ID` and `LANGSMITH_AGENT_ENVIRONMENT` are optional labels;
set `LANGSMITH_ENDPOINT` for a non-US region and `LANGSMITH_WORKSPACE_ID` if your key spans
several workspaces.

Tracing can transmit user prompts, retrieved PDF passages and tool results to LangSmith, so
enable it only for data you are allowed to share. The app shows a warning while it is on.
See the [LangSmith tracing guide](https://docs.langchain.com/langsmith/trace-with-langchain).

The sidebar also shows local runtime totals for requests, error rate, average
latency, tool success, model retries, and fallback use. These aggregate counts
are stored in `chatbot.db` without message or document content. They do not
depend on LangSmith and are useful when tracing is disabled.

## Streamlit workspace

The chat workspace renders assistant answers as Markdown, including
syntax-highlighted code blocks, and provides a per-answer copy button and a
downloadable PDF transcript. RAG tool results expose their retrieved passages
and page citations in the answer's Sources panel. Agent activity shows each
tool's completion status and elapsed time. The existing sidebar supports
multiple PDFs per conversation, individual document deletion, usage metrics,
and LangSmith status.

The model settings panel allows automatic intent-based routing or selection of
a model already configured through the OpenRouter environment settings. The
selector does not discover models from OpenRouter or configure new model IDs;
set the relevant `.env` values and restart the app to change its options.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `RAG_USER_ID` | `local-user` | Stable owner ID for this single-user app |
| `RAG_REQUIRE_AUTH` | `false` | Require Google OIDC sign-in; enabled by the Docker image |
| `RAG_DATABASE_PATH` | `chatbot.db` | SQLite database path for chat history and metrics |
| `RAG_QDRANT_PATH` | `qdrant_storage` | Persistent local Qdrant data directory when no server URL is set |
| `RAG_QDRANT_URL` | unset | Optional Qdrant server URL; used by Docker Compose |
| `RAG_QDRANT_API_KEY` | unset | Optional Qdrant server API key |
| `RAG_QDRANT_COLLECTION` | `rag_documents_bge_small_en_v1.5` | Qdrant collection name (change it when you change embedding model) |
| `RAG_EMBEDDING_PROVIDER` | `local` | `local` (free, on-device) or `openrouter` |
| `RAG_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model used when the provider is `local` |
| `RAG_CHUNK_STRATEGY` | `section` | `recursive`, `semantic`, `section`, or `parent_child` |
| `RAG_RETRIEVAL_MODE` | `hybrid` | `vector_only`, `bm25_only`, or `hybrid` |
| `RAG_CHUNK_SIZE` | `1000` | Chunk size for recursive/section/semantic strategies |
| `RAG_CHUNK_OVERLAP` | `150` | Overlap for recursive/section/parent chunks |
| `RAG_RETRIEVAL_CANDIDATES` | `20` | Candidates from each search method before fusion |
| `RAG_FINAL_RESULTS` | `5` | Maximum chunks sent to the answer model |
| `RAG_RELEVANCE_THRESHOLD` | `0.25` | Minimum Qdrant similarity score for vector candidates |
| `RAG_SEMANTIC_SIMILARITY_THRESHOLD` | `0.65` | Sentence split threshold for semantic chunks |
| `RAG_PARENT_CHUNK_SIZE` | `2400` | Parent size for `parent_child` |
| `RAG_CHILD_CHUNK_SIZE` | `500` | Indexed child size for `parent_child` |
| `RAG_OCR_LANGUAGE` | `eng` | Tesseract language |
| `RAG_OCR_DPI` | `200` | OCR rendering resolution |
| `MAX_QUERY_LENGTH` | `4000` | Maximum user/tool query size |
| `MAX_TOOL_ROUNDS` | `5` | Maximum agent tool-call rounds per user turn |
| `MAX_DOCUMENT_CONTENT_CHARS` | `18000` | Character budget for each map/reduce summarization batch |
| `RAG_API_TOKEN` | unset | Shared bearer token required by FastAPI; required in Docker Compose |
| `RAG_API_URL` | unset | FastAPI URL used by Streamlit when configured |
| `OPENROUTER_MODEL` | `nvidia/nemotron-3.5-super-vl:free` | Default model used by task-specific model settings |
| `OPENROUTER_RAG_MODEL` | `OPENROUTER_MODEL` | Model for RAG/general answers |
| `OPENROUTER_EMBEDDING_MODEL` | `nvidia/nemotron-3.5-embed-8b:free` | Hosted embedding model, only used when `RAG_EMBEDDING_PROVIDER=openrouter` |
| `OPENROUTER_VISION_MODEL` | unset | Optional image-capable model for multimodal graph inputs |
| `OPENROUTER_FALLBACK_MODEL` | `OPENROUTER_MODEL` | Fallback for RAG answers; set to a different compatible model to activate fallback |
| `OPENROUTER_VISION_FALLBACK_MODEL` | unset | Optional fallback for the vision model |
| `OPENROUTER_TIMEOUT_SECONDS` | `45` | Chat request timeout |
| `OPENROUTER_RETRY_ATTEMPTS` | `2` | Total attempts per model before fallback |
| `OPENROUTER_EVAL_MODEL` | `OPENROUTER_RAG_MODEL` | Optional Ragas judge model |
| `LANGSMITH_TRACING` | `false` | Enable LangChain/LangGraph traces to LangSmith |
| `LANGSMITH_API_KEY` | unset | LangSmith API key, required when tracing is enabled |
| `LANGSMITH_PROJECT` | `agentic-rag-pdf-chatbot` | LangSmith project that receives the traces |
| `LANGSMITH_AGENT_ID` | unset | Optional agent identifier added to trace metadata |
| `LANGSMITH_AGENT_ENVIRONMENT` | `local` | LangSmith trace environment: `local`, `development`, `staging`, or `production` |
| `LANGSMITH_ENDPOINT` | SDK default | Optional regional LangSmith API endpoint |
| `LANGSMITH_WORKSPACE_ID` | unset | Optional workspace selector for multi-workspace API keys |

The memory tool can modify only the local response-style preference and requires
an explicit user request. Add a human confirmation gate before introducing
tools that send, purchase, or delete external data.

## Tests

Run the unit tests and offline dataset validation:

```powershell
uv run python -m unittest discover -s tests
uv run python -m evaluation.run_evaluation
```
