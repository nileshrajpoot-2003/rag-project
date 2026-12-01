# RAG PDF Chatbot

## Setup

1. Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`.
2. Create and activate a virtual environment, then install dependencies:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. Run the app:

   ```powershell
   streamlit run streamlit_rag_frontend.py
   ```

Local Streamlit runs do not require sign-in by default and should stay bound to
localhost. For a Google-authenticated Docker deployment, see
[Docker deployment](#docker-deployment).

Scanned PDFs use PyMuPDF's Tesseract OCR integration. Install Tesseract OCR and
make sure `tesseract.exe` is on `PATH`; set `RAG_OCR_LANGUAGE` to an installed
Tesseract language code when needed. Text PDFs do not require Tesseract.

## Docker deployment

The Docker image requires Google OIDC sign-in and stores SQLite and Qdrant data
in a persistent Docker volume. It publishes on `127.0.0.1:8502` only; put it
behind an HTTPS reverse proxy for remote access, with WebSocket proxying enabled.
Proxy to port 8502, not the unauthenticated local-development app on port 8501.
Keep this deployment to one app instance because embedded Qdrant storage is not
shared or safe for multiple replicas.

1. Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`. Keep `.env` on
   the host; it is excluded from the Docker build.
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`. Create a
   Google OAuth web client and set its client ID and secret. Set `redirect_uri`
   to `https://YOUR_DOMAIN/oauth2callback`, register that exact URI with Google,
   and replace `cookie_secret` with a randomly generated secret of at least 32
   characters. The secrets file is ignored by Git and mounted read-only.
3. Start the app with `docker compose up --build -d`.

The named `rag-data` volume survives container restarts and `docker compose
down`; `docker compose down -v` deletes it. Back it up regularly. Existing local
`chatbot.db` and `qdrant_storage/` are not copied into the Docker volume
automatically. Do not copy SQLite or Qdrant data while the local app is writing
to it; stop the app and make a consistent backup before migrating it.

## RAG pipeline

- PyMuPDF validates PDFs, extracts page-level text and tables, detects likely
  headings, and invokes OCR for image-based pages.
- `RAG_CHUNK_STRATEGY` supports `recursive`, `semantic`, `section`, and
  `parent_child`. Semantic chunking makes additional embedding API calls.
- The default embedding model is OpenRouter's free
  `nvidia/nemotron-3.5-embed-8b:free`; it still requires a valid OpenRouter API
  key and is subject to provider availability and rate limits.
- Qdrant persists document vectors and metadata under `RAG_QDRANT_PATH`
  (default: `qdrant_storage/`). FAISS was in-memory, so old uploaded PDFs need
  to be uploaded again once after upgrading. A separate collection is used for
  the new embedding model because vectors from different models must not be mixed;
  previously indexed PDFs need to be re-uploaded into it.
- Each vector is scoped by the authenticated Google account, conversation
  thread, and document.
  Semantic Qdrant search and BM25 keyword search use the same user/thread
  filter and are fused with Reciprocal Rank Fusion. Candidate chunks are
  reranked by embedding cosine similarity and filtered using
  `RAG_RELEVANCE_THRESHOLD`.
- Answers grounded in uploaded files include source filenames and page
  citations. If no retrieved chunks meet the relevance threshold, the chatbot
  is instructed to say the document does not contain enough information.
- Multiple PDFs can be indexed in one chat, and individual PDFs can be removed
  from the sidebar. Re-uploading the same file to the same conversation reuses
  its stored vectors instead of generating embeddings again.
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
does not provide application-level rate limits or quotas. Qdrant's embedded
local storage is intended for one app process. Back up its persistent volume to
preserve indexed documents, conversations, and preferences.

Indexing sends extracted PDF text to the configured OpenRouter embedding API.
Questions and retrieved passages are sent to the configured OpenRouter chat
model. Web-search queries are sent to DuckDuckGo. LangSmith tracing is disabled
by default; if enabled, prompts, retrieved passages, and tool inputs/outputs
are sent to LangSmith. Review each provider's terms and retention settings
before uploading sensitive documents.

The relevance threshold and chunking settings are configurable because their
best values depend on the embedding model and the documents. Try the available
strategies and thresholds against representative questions from your own PDFs.

## Evaluation

The opt-in benchmark in `evaluation/test_cases.jsonl` contains 39 cases for
document QA, multi-chunk retrieval, unsupported questions, document operations,
ambiguity, malformed input, and adversarial prompts. It uses a synthetic four-page PDF and
a temporary Qdrant directory, so it does not change the app's documents or chat
history.

Validate the dataset without making API calls:

```powershell
python -m evaluation.run_evaluation
```

Run the live benchmark (uses OpenRouter):

```powershell
python -m evaluation.run_evaluation --run
```

Use `--limit 3` for a smaller live smoke test. The JSON report defaults to
`evaluation/results/latest.json` and includes tool-selection and argument
accuracy, expected tool outcomes, answer checks, tool-call counts, model retry
rate and fallback counts, page-based context precision/recall, and citation
accuracy. Retry-rate metrics count benchmark cases that needed at least one
model retry; tool execution failure rate counts failed tool results. The
adversarial case also reports secret-leak checks, and generated reports redact
API-key-shaped values.
Ragas judge scores for faithfulness, answer relevancy, context precision, and
context recall are optional and make additional model calls:

```powershell
python -m pip install -r requirements-eval.txt
python -m evaluation.run_evaluation --run --ragas
```

Set `OPENROUTER_EVAL_MODEL` to choose the judge model; it defaults to the RAG
model setting. Live benchmark and Ragas runs may incur provider usage and are
intentionally not run by the regular unit-test suite.

## Observability

LangSmith tracing is disabled by default. To enable it, create a LangSmith
agent, create an API key in that workspace, and set these values in `.env`:

```text
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_AGENT_ID=your-agent-id
LANGSMITH_AGENT_ENVIRONMENT=local
```

Set `LANGSMITH_ENDPOINT` for a non-US region and `LANGSMITH_WORKSPACE_ID` when
the API key is associated with multiple workspaces. Restart Streamlit after
changing these settings. With tracing enabled, LangChain/LangGraph traces
include model, graph, tool, and retrieval runs with timing, token metadata, and
inputs/outputs. This can transmit user prompts, PDF passages, and tool results
to LangSmith; enable it only for data permitted by your privacy and retention
requirements. The app displays a warning while tracing is enabled and uses a
hashed thread ID in its explicit trace metadata.
For setup details, see the [LangSmith tracing guide](https://docs.langchain.com/langsmith/trace-with-langchain).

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
| `RAG_QDRANT_PATH` | `qdrant_storage` | Persistent local Qdrant data directory |
| `RAG_QDRANT_COLLECTION` | `rag_documents_nvidia_embed_8b` | Qdrant collection name |
| `RAG_CHUNK_STRATEGY` | `section` | `recursive`, `semantic`, `section`, or `parent_child` |
| `RAG_CHUNK_SIZE` | `1000` | Chunk size for recursive/section/semantic strategies |
| `RAG_CHUNK_OVERLAP` | `150` | Overlap for recursive/section/parent chunks |
| `RAG_RETRIEVAL_CANDIDATES` | `20` | Candidates from each search method before fusion |
| `RAG_FINAL_RESULTS` | `5` | Maximum chunks sent to the answer model |
| `RAG_RELEVANCE_THRESHOLD` | `0.25` | Minimum cosine score for final context |
| `RAG_SEMANTIC_SIMILARITY_THRESHOLD` | `0.65` | Sentence split threshold for semantic chunks |
| `RAG_PARENT_CHUNK_SIZE` | `2400` | Parent size for `parent_child` |
| `RAG_CHILD_CHUNK_SIZE` | `500` | Indexed child size for `parent_child` |
| `RAG_OCR_LANGUAGE` | `eng` | Tesseract language |
| `RAG_OCR_DPI` | `200` | OCR rendering resolution |
| `MAX_QUERY_LENGTH` | `4000` | Maximum user/tool query size |
| `MAX_TOOL_ROUNDS` | `5` | Maximum agent tool-call rounds per user turn |
| `MAX_DOCUMENT_CONTENT_CHARS` | `18000` | Maximum source text supplied by document summarization |
| `OPENROUTER_MODEL` | `nvidia/nemotron-3.5-super-vl:free` | Default model used by task-specific model settings |
| `OPENROUTER_RAG_MODEL` | `OPENROUTER_MODEL` | Model for RAG/general answers |
| `OPENROUTER_EMBEDDING_MODEL` | `nvidia/nemotron-3.5-embed-8b:free` | OpenRouter embedding model used to index and retrieve PDF passages |
| `OPENROUTER_VISION_MODEL` | unset | Optional image-capable model for multimodal graph inputs |
| `OPENROUTER_FALLBACK_MODEL` | `OPENROUTER_MODEL` | Fallback for RAG answers; set to a different compatible model to activate fallback |
| `OPENROUTER_VISION_FALLBACK_MODEL` | unset | Optional fallback for the vision model |
| `OPENROUTER_TIMEOUT_SECONDS` | `45` | Chat request timeout |
| `OPENROUTER_RETRY_ATTEMPTS` | `2` | Total attempts per model before fallback |
| `OPENROUTER_EVAL_MODEL` | `OPENROUTER_RAG_MODEL` | Optional Ragas judge model |
| `LANGSMITH_TRACING` | `false` | Enable LangChain/LangGraph traces to LangSmith |
| `LANGSMITH_API_KEY` | unset | LangSmith workspace API key, required when tracing is enabled |
| `LANGSMITH_AGENT_ID` | unset | Existing LangSmith agent identifier, required when tracing is enabled |
| `LANGSMITH_AGENT_ENVIRONMENT` | `local` | LangSmith trace environment: `local`, `development`, `staging`, or `production` |
| `LANGSMITH_ENDPOINT` | SDK default | Optional regional LangSmith API endpoint |
| `LANGSMITH_WORKSPACE_ID` | unset | Optional workspace selector for multi-workspace API keys |

The memory tool can modify only the local response-style preference and requires
an explicit user request. Add a human confirmation gate before introducing
tools that send, purchase, or delete external data.

## Tests

Run the focused pipeline tests:

```powershell
python -m unittest discover -s tests
```
