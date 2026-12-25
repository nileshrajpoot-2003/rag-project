import base64
import json
import logging
import os
import time
import uuid
from types import SimpleNamespace

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from api_client import delete_document as api_delete_document
from api_client import stream_chat as api_stream_chat
from api_client import upload_document as api_upload_document

st.set_page_config(
    page_title="RAG AI Workspace",
    page_icon="📚",
    layout="wide",
)

_GOOGLE_METADATA_URL = "https://accounts.google.com/.well-known/openid-configuration"
_require_auth_value = os.getenv("RAG_REQUIRE_AUTH", "false").strip().lower()
if _require_auth_value not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
    raise ValueError("RAG_REQUIRE_AUTH must be a boolean value.")
_AUTH_REQUIRED = _require_auth_value in {"1", "true", "yes", "on"}
_API_ENABLED = bool(os.getenv("RAG_API_URL", "").strip())
# Public demo mode: no sign-in, but every browser session gets its own private
# identity so visitors never see each other's chats or documents.
_DEMO_MODE = os.getenv("RAG_DEMO_MODE", "false").strip().lower() in {"1", "true", "yes", "on"}
_DEMO_MESSAGE_LIMIT = int(os.getenv("RAG_DEMO_MESSAGE_LIMIT", "25"))


def _authenticated_user_id() -> str:
    if _DEMO_MODE and not _AUTH_REQUIRED:
        if "_demo_user_id" not in st.session_state:
            st.session_state["_demo_user_id"] = f"demo:{uuid.uuid4().hex}"
        return st.session_state["_demo_user_id"]
    if not _AUTH_REQUIRED:
        return os.getenv("RAG_USER_ID", "local-user").strip() or "local-user"

    try:
        auth_settings = st.secrets.get("auth", {})
    except StreamlitSecretNotFoundError:
        auth_settings = {}

    required_settings = (
        "redirect_uri",
        "cookie_secret",
        "client_id",
        "client_secret",
        "server_metadata_url",
    )
    missing_settings = [
        key
        for key in required_settings
        if not isinstance(auth_settings.get(key), str)
        or not auth_settings[key].strip()
    ]
    if missing_settings:
        st.error(
            "Google sign-in is required but its Streamlit secrets are incomplete. "
            "Configure [auth] in .streamlit/secrets.toml."
        )
        st.stop()
    if auth_settings["server_metadata_url"] != _GOOGLE_METADATA_URL:
        st.error("Configure Google as the OIDC provider in [auth].")
        st.stop()
    if len(auth_settings["cookie_secret"]) < 32:
        st.error("The OIDC cookie_secret must be at least 32 characters.")
        st.stop()

    if not st.user.is_logged_in:
        st.title("Sign in to RAG AI Workspace")
        st.button("Sign in with Google", on_click=st.login)
        st.stop()

    subject = st.user.get("sub")
    if not isinstance(subject, str) or not subject.strip():
        st.error("Google did not provide a valid stable account identifier.")
        st.stop()
    return f"google:{subject.strip()}"


USER_ID = _authenticated_user_id()

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from openai import APIStatusError

from frontend_utils import (
    conversation_to_pdf,
    extract_rag_sources,
    message_content_to_text,
)
from langgraph_rag_backend import (
    AVAILABLE_CHAT_MODELS,
    DEFAULT_CHAT_MODEL,
    LANGSMITH_TRACING_ENABLED,
    MAX_QUERY_LENGTH,
    MAX_TOOL_ROUNDS,
    RAG_CHAT_MODEL,
    chatbot,
    delete_document,
    get_observability_metrics,
    get_model_usage,
    get_user_preferences,
    ingest_pdf,
    is_explicit_memory_request,
    langsmith_run_metadata,
    list_thread_documents,
    memory_tool,
    record_chat_request_metrics,
    retrieve_all_threads,
    scoped_thread_id,
    thread_document_metadata,
)


# =========================== Utilities ===========================
def generate_thread_id():
    return uuid.uuid4()


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id):
    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": scoped_thread_id(USER_ID, thread_id),
            }
        }
    )
    return state.values.get("messages", [])


def record_turn_metrics(
    thread_id,
    previous_message_count,
    started_at,
    succeeded,
    retry_tracker,
):
    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": scoped_thread_id(USER_ID, thread_id),
            }
        }
    ).values
    messages = state.get("messages", [])
    turn_messages = messages[previous_message_count:]
    tool_messages = [
        message for message in turn_messages if isinstance(message, ToolMessage)
    ]
    tool_failures = 0
    for message in tool_messages:
        content = message.content
        if isinstance(content, str):
            try:
                content = json.loads(content)
            except json.JSONDecodeError:
                content = {}
        if message.status == "error" or (
            isinstance(content, dict) and content.get("error")
        ):
            tool_failures += 1

    model_metrics = state.get("model_metrics", {})
    record_chat_request_metrics(
        thread_id=thread_id,
        duration_ms=max(0, int((time.perf_counter() - started_at) * 1000)),
        succeeded=succeeded,
        tool_calls=len(tool_messages),
        tool_failures=tool_failures,
        model_calls=int(model_metrics.get("model_calls", 0)),
        retry_attempts=max(
            int(model_metrics.get("retry_attempts", 0)),
            retry_tracker["attempts"],
        ),
        fallback_calls=max(
            int(model_metrics.get("fallback_calls", 0)),
            retry_tracker["fallback_calls"],
        ),
        user_id=USER_ID,
    )
    return state


def render_copy_button(answer):
    encoded_answer = base64.b64encode(answer.encode("utf-8")).decode("ascii")
    button_id = f"copy-{uuid.uuid4().hex}"
    st.html(
        f"""
        <button id="{button_id}" type="button"
          style="border:1px solid #cbd5e1;border-radius:6px;padding:6px 12px;
          background:#ffffff;color:#1e293b;cursor:pointer;font-size:13px">
          Copy answer
        </button>
        <script>
        const bytes = Uint8Array.from(atob("{encoded_answer}"),
          character => character.charCodeAt(0));
        const answerText = new TextDecoder().decode(bytes);
        const copyButton = document.getElementById("{button_id}");
        copyButton.addEventListener("click", async () => {{
          let copied = false;
          try {{
            await navigator.clipboard.writeText(answerText);
            copied = true;
          }} catch (error) {{
            try {{
              const field = document.createElement("textarea");
              field.value = answerText;
              document.body.appendChild(field);
              field.select();
              copied = document.execCommand("copy");
              field.remove();
            }} catch (fallbackError) {{
              copied = false;
            }}
          }}
          copyButton.textContent = copied ? "Copied" : "Copy unavailable";
        }});
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources and retrieved passages ({len(sources)})"):
        for source in sources:
            st.markdown(f"**{source['citation']}**")
            excerpt = source["text"].strip()
            st.caption(
                excerpt if len(excerpt) <= 500 else f"{excerpt[:497].rstrip()}..."
            )


def render_tool_activity(activity):
    if not activity:
        return
    with st.expander("Agent activity"):
        for item in activity:
            duration = item.get("duration_seconds")
            duration_text = (
                f" · {duration:.2f}s" if duration is not None else ""
            )
            st.write(
                f"**{item['tool']}** · {item['status']}{duration_text}"
            )


# ======================= Session Initialization ===================
if st.session_state.get("_authenticated_user_id") != USER_ID:
    for key in ("message_history", "thread_id", "chat_threads"):
        st.session_state.pop(key, None)
    st.session_state["_authenticated_user_id"] = USER_ID

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads(USER_ID)

add_thread(st.session_state["thread_id"])

thread_key = str(st.session_state["thread_id"])
thread_docs = list_thread_documents(USER_ID, thread_key)
checkpoint_thread_key = scoped_thread_id(USER_ID, thread_key)
model_usage = get_model_usage(checkpoint_thread_key)
observability_metrics = get_observability_metrics(USER_ID)
user_preferences = get_user_preferences(USER_ID)
threads = st.session_state["chat_threads"][::-1]
selected_thread = None

# ============================ Sidebar ============================
st.sidebar.title("Agentic RAG PDF Chatbot")
if _DEMO_MODE:
    st.sidebar.warning(
        "Public demo. Do not upload private or sensitive documents. "
        "Your chats and files are kept only for this browser session and are "
        f"cleared when the demo restarts. Limit: {_DEMO_MESSAGE_LIMIT} questions per session."
    )
if _AUTH_REQUIRED:
    st.sidebar.caption(f"Signed in as {st.user.get('email', 'Google user')}")
    st.sidebar.button("Sign out", on_click=st.logout, use_container_width=True)
st.sidebar.markdown(f"**Thread ID:** `{thread_key}`")
model_usage_caption = st.sidebar.empty()
if model_usage["calls"]:
    model_usage_caption.caption(
        f"Model usage in this chat: {model_usage['calls']} calls, "
        f"{model_usage['total_tokens']} tokens"
    )
st.sidebar.subheader("Runtime observability")
st.sidebar.caption(
    "LangSmith tracing: enabled"
    if LANGSMITH_TRACING_ENABLED
    else "LangSmith tracing: disabled (local metrics only)"
)
if LANGSMITH_TRACING_ENABLED:
    st.sidebar.warning(
        "Prompts, retrieved passages, and tool inputs/outputs are sent to LangSmith."
    )


def render_observability_metrics(metrics):
    request_value = metrics["requests"]
    error_rate = metrics["error_rate"]
    response_time = metrics["average_response_seconds"]
    tool_success_rate = metrics["tool_success_rate"]
    metric_columns = st.sidebar.columns(2)
    metric_columns[0].metric("Requests", request_value)
    metric_columns[1].metric(
        "Error rate",
        "—" if error_rate is None else f"{error_rate:.1%}",
    )
    metric_columns = st.sidebar.columns(2)
    metric_columns[0].metric(
        "Avg response",
        "—" if response_time is None else f"{response_time:.2f}s",
    )
    metric_columns[1].metric(
        "Tool success",
        "—" if tool_success_rate is None else f"{tool_success_rate:.1%}",
    )
    st.sidebar.caption(
        f"Model calls: {metrics['model_calls']} · retries: "
        f"{metrics['retry_attempts']} · fallbacks: {metrics['fallback_calls']}"
    )


render_observability_metrics(observability_metrics)
if user_preferences.get("response_style"):
    preference_row = st.sidebar.columns([5, 1])
    preference_row[0].caption(
        f"Saved response style: {user_preferences['response_style']}"
    )
    if preference_row[1].button("Forget", key="forget-response-style"):
        memory_tool.invoke(
            {"action": "forget"},
            config={
                "configurable": {
                    "user_id": USER_ID,
                    "memory_write_allowed": True,
                }
            },
        )
        st.rerun()

with st.sidebar.expander("Model and application settings"):
    model_options = ["Auto (RAG model)", *AVAILABLE_CHAT_MODELS]
    st.selectbox(
        "Chat model",
        model_options,
        key="chat_model_selection",
        help=(
            "Auto uses the RAG model. Manual choices are limited "
            "to model IDs configured in .env."
        ),
    )
    st.caption(f"Default: `{DEFAULT_CHAT_MODEL}`")
    st.caption(f"RAG: `{RAG_CHAT_MODEL}`")
    st.caption(f"Maximum tool rounds: {MAX_TOOL_ROUNDS}")
    st.caption(
        "When web search is used, the search query is sent to DuckDuckGo; "
        "uploaded PDF files are not sent."
    )

if st.session_state["message_history"]:
    st.sidebar.download_button(
        "Download conversation as PDF",
        data=conversation_to_pdf(st.session_state["message_history"]),
        file_name=f"conversation-{thread_key[:8]}.pdf",
        mime="application/pdf",
        key=f"download-conversation-{thread_key}",
        use_container_width=True,
    )

if st.sidebar.button("New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

if thread_docs:
    st.sidebar.success(f"{len(thread_docs)} document(s) indexed for this chat.")
    for document in thread_docs:
        row = st.sidebar.columns([5, 1])
        row[0].caption(
            f"`{document['filename']}` "
            f"({document['chunks']} chunks, {document['documents']} pages)"
        )
        if row[1].button(
            "Delete",
            key=f"delete-document-{thread_key}-{document['document_id']}",
        ):
            if _API_ENABLED:
                api_delete_document(
                    thread_key,
                    document["document_id"],
                    USER_ID,
                )
            else:
                delete_document(USER_ID, thread_key, document["document_id"])
            st.rerun()
else:
    st.sidebar.info("No PDF indexed yet.")

uploaded_pdfs = st.sidebar.file_uploader(
    "Upload PDFs for this chat",
    type=["pdf"],
    accept_multiple_files=True,
)
if uploaded_pdfs:
    st.sidebar.caption("Next step: click **Index PDF(s)** below to make the files searchable.")
if uploaded_pdfs and st.sidebar.button("Index PDF(s)", use_container_width=True):
    failures = 0
    with st.sidebar.status("Indexing PDFs…", expanded=True) as status_box:
        for uploaded_pdf in uploaded_pdfs:
            try:
                if _API_ENABLED:
                    summary = api_upload_document(
                        uploaded_pdf.getvalue(),
                        uploaded_pdf.name,
                        thread_key,
                        USER_ID,
                    )
                else:
                    summary = ingest_pdf(
                        uploaded_pdf.getvalue(),
                        thread_id=thread_key,
                        filename=uploaded_pdf.name,
                        user_id=USER_ID,
                    )
            except (ValueError, RuntimeError) as exc:
                failures += 1
                st.sidebar.error(f"{uploaded_pdf.name}: {exc}")
            except APIStatusError as exc:
                failures += 1
                if exc.status_code == 402:
                    st.sidebar.error(
                        f"{uploaded_pdf.name}: The embedding provider has no "
                        "available credits. Add credits or configure another "
                        "embedding provider; this PDF was not indexed."
                    )
                else:
                    st.sidebar.error(
                        f"{uploaded_pdf.name}: Embedding request failed "
                        f"(HTTP {exc.status_code}): {exc}"
                    )
            else:
                result = (
                    "Already indexed"
                    if summary["already_indexed"]
                    else "Indexed"
                )
                st.sidebar.write(
                    f"{result}: `{summary['filename']}` "
                    f"({summary['chunks']} chunks)"
                )
        status_box.update(
            label="Indexing completed" if not failures else "Some PDFs failed",
            state="complete" if not failures else "error",
            expanded=bool(failures),
        )
    st.rerun()

st.sidebar.subheader("Past conversations")
if not threads:
    st.sidebar.write("No past conversations yet.")
else:
    for thread_id in threads:
        if st.sidebar.button(str(thread_id), key=f"side-thread-{thread_id}"):
            selected_thread = thread_id

# ============================ Main Layout ========================
st.title("RAG AI Workspace")
st.caption("Chat with your PDFs, run agent tools, and inspect grounded sources.")
workspace_metrics = st.columns(4)
workspace_metrics[0].metric("Documents", len(thread_docs))
workspace_metrics[1].metric(
    "Pages",
    sum(document["documents"] for document in thread_docs),
)
workspace_metrics[2].metric(
    "Indexed chunks",
    sum(document["chunks"] for document in thread_docs),
)
workspace_metrics[3].metric("Model calls", model_usage["calls"])

# Chat area
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            content = message_content_to_text(message["content"])
            st.markdown(content, unsafe_allow_html=False)
            render_copy_button(content)
            render_sources(message.get("sources", []))
            render_tool_activity(message.get("tool_activity", []))
        else:
            st.text(message["content"])

user_input = st.chat_input(
    "Ask questions about your PDFs",
    max_chars=MAX_QUERY_LENGTH,
)

if user_input and _DEMO_MODE:
    st.session_state["_demo_questions"] = st.session_state.get("_demo_questions", 0) + 1
    if st.session_state["_demo_questions"] > _DEMO_MESSAGE_LIMIT:
        st.warning(
            f"Demo limit reached ({_DEMO_MESSAGE_LIMIT} questions per session). "
            "Run the project locally from GitHub for unlimited use."
        )
        user_input = None

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    CONFIG = {
        "configurable": {
            "thread_id": checkpoint_thread_key,
            "document_thread_id": thread_key,
            "user_id": USER_ID,
            "has_documents": bool(thread_docs),
            "memory_write_allowed": is_explicit_memory_request(user_input),
            "model_override": (
                None
                if st.session_state["chat_model_selection"]
                == "Auto (RAG model)"
                else st.session_state["chat_model_selection"]
            ),
            "_model_retry_tracker": {"attempts": 0, "fallback_calls": 0},
        },
        "metadata": langsmith_run_metadata(checkpoint_thread_key, "streamlit"),
        "tags": ["agentic-rag", "streamlit"],
        "run_name": "chat_turn",
        "recursion_limit": 3 * MAX_TOOL_ROUNDS + 10,
    }

    previous_messages = chatbot.get_state(
        config={"configurable": {"thread_id": checkpoint_thread_key}}
    ).values.get("messages", [])
    retry_tracker = CONFIG["configurable"]["_model_retry_tracker"]
    started_at = time.perf_counter()
    turn_sources = []
    status_holder = {"box": None}
    tool_activity = []
    tool_starts = {}
    pending_tools = {}
    tool_activity_by_id = {}

    def start_tool(name, tool_call_id=None):
        if not name:
            return
        key = tool_call_id or f"{name}:{len(tool_activity)}"
        if key in tool_starts:
            return
        tool_starts[key] = time.perf_counter()
        item = {
            "tool": name,
            "status": "Running",
            "duration_seconds": None,
        }
        pending_tools.setdefault(name, []).append(key)
        tool_activity.append(item)
        tool_activity_by_id[key] = item
        if status_holder["box"] is None:
            status_holder["box"] = st.status(
                f"Running `{name}` …", expanded=True
            )
        else:
            status_holder["box"].update(
                label=f"Running `{name}` …",
                state="running",
                expanded=True,
            )

    def finish_tool(message_chunk):
        name = getattr(message_chunk, "name", None) or "tool"
        call_id = getattr(message_chunk, "tool_call_id", None)
        key = call_id if call_id in tool_starts else None
        if key is None:
            available = pending_tools.get(name, [])
            key = next(
                (
                    pending_key
                    for pending_key in available
                    if pending_key in tool_starts
                ),
                None,
            )
        if key is None:
            start_tool(name, call_id)
            key = call_id or f"{name}:{len(tool_activity) - 1}"
        started = tool_starts.pop(key, time.perf_counter())
        if key in pending_tools.get(name, []):
            pending_tools[name].remove(key)
        item = tool_activity_by_id.get(key)
        content = message_chunk.content
        if isinstance(content, str):
            try:
                content = json.loads(content)
            except json.JSONDecodeError:
                content = {}
        failed = message_chunk.status == "error" or (
            isinstance(content, dict) and bool(content.get("error"))
        )
        status = "Failed" if failed else "Completed"
        duration = max(0.0, time.perf_counter() - started)
        if item is not None:
            item["status"] = status
            item["duration_seconds"] = duration
        if status_holder["box"] is not None:
            status_holder["box"].update(
                label=f"{status} `{name}` in {duration:.2f}s",
                state="running",
                expanded=True,
            )

    def ai_only_stream():
        if _API_ENABLED:
            for event in api_stream_chat(
                user_input,
                thread_key,
                USER_ID,
                bool(thread_docs),
                CONFIG["configurable"]["model_override"],
            ):
                if event["event"] == "tool_call":
                    start_tool(event.get("name"), event.get("tool_call_id"))
                elif event["event"] == "tool_result":
                    finish_tool(
                        SimpleNamespace(
                            name=event.get("name"),
                            tool_call_id=event.get("tool_call_id"),
                            status=event.get("status", "success"),
                            content=event.get("content"),
                        )
                    )
                elif event["event"] == "token":
                    yield event.get("text", "")
            return

        for message_chunk, _ in chatbot.stream(
            {"messages": [HumanMessage(content=user_input)]},
            config=CONFIG,
            stream_mode="messages",
        ):
            if isinstance(message_chunk, ToolMessage):
                finish_tool(message_chunk)
            else:
                for tool_call in getattr(message_chunk, "tool_calls", []) or []:
                    start_tool(tool_call.get("name"), tool_call.get("id"))
                for call_chunk in getattr(
                    message_chunk,
                    "tool_call_chunks",
                    [],
                ) or []:
                    start_tool(call_chunk.get("name"), call_chunk.get("id"))

            if isinstance(message_chunk, AIMessage):
                if isinstance(message_chunk.content, str):
                    yield message_chunk.content

    try:
        with st.chat_message("assistant"):
            ai_message = st.write_stream(ai_only_stream())
            if ai_message:
                render_copy_button(ai_message)
            if status_holder["box"] is not None:
                failed_tools = sum(
                    item["status"] == "Failed" for item in tool_activity
                )
                status_holder["box"].update(
                    label=(
                        f"Agent finished · {failed_tools} tool failure(s)"
                        if failed_tools
                        else "Agent finished"
                    ),
                    state="error" if failed_tools else "complete",
                    expanded=False,
                )
            model_state = record_turn_metrics(
                thread_key,
                len(previous_messages),
                started_at,
                succeeded=True,
                retry_tracker=retry_tracker,
            )
            model_metrics = model_state.get("model_metrics", {})
            if model_metrics:
                fallback_label = (
                    " (fallback)" if model_metrics["fallback_used"] else ""
                )
                fallback_reason = (
                    f", primary failed with {model_metrics['fallback_reason']}"
                    if model_metrics["fallback_used"]
                    and model_metrics.get("fallback_reason")
                    else ""
                )
                st.caption(
                    f"Model: `{model_metrics['model']}` "
                    f"({model_metrics['task']}{fallback_label}{fallback_reason}); "
                    f"{model_metrics['input_tokens'] + model_metrics['output_tokens']} "
                    "tokens this call"
                )
            turn_messages = model_state.get("messages", [])[len(previous_messages) :]
            turn_sources = extract_rag_sources(turn_messages)
            render_sources(turn_sources)
            render_tool_activity(tool_activity)
    except Exception as error:
        logging.getLogger(__name__).exception("Chat turn failed.")
        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="❌ Request failed",
                state="error",
                expanded=False,
            )
        for item in tool_activity:
            if item["status"] == "Running":
                item["status"] = "Failed"
                item["duration_seconds"] = max(
                    0.0,
                    time.perf_counter() - started_at,
                )
        record_turn_metrics(
            thread_key,
            len(previous_messages),
            started_at,
            succeeded=False,
            retry_tracker=retry_tracker,
        )
        st.error(
            f"Chat request failed ({type(error).__name__}). "
            "Check the application log or LangSmith trace for details."
        )
        render_tool_activity(tool_activity)
    else:
        st.session_state["message_history"].append(
            {
                "role": "assistant",
                "content": ai_message,
                "sources": turn_sources,
                "tool_activity": [dict(item) for item in tool_activity],
            }
        )

    doc_meta = thread_document_metadata(thread_key, USER_ID)
    if doc_meta:
        st.caption(
            f"Document indexed: {doc_meta.get('filename')} "
            f"(chunks: {doc_meta.get('chunks')}, pages: {doc_meta.get('documents')})"
        )
    render_observability_metrics(get_observability_metrics(USER_ID))

st.divider()

if selected_thread:
    st.session_state["thread_id"] = selected_thread
    messages = load_conversation(selected_thread)

    temp_messages = []
    pending_sources = []
    pending_activity = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            pending_sources = []
            pending_activity = []
            temp_messages.append(
                {"role": "user", "content": message_content_to_text(msg.content)}
            )
        elif isinstance(msg, ToolMessage):
            pending_sources.extend(extract_rag_sources([msg]))
            pending_activity.append(
                {
                    "tool": msg.name or "tool",
                    "status": (
                        "Failed"
                        if msg.status == "error"
                        else "Completed"
                    ),
                    "duration_seconds": None,
                }
            )
        elif isinstance(msg, AIMessage):
            content = message_content_to_text(msg.content)
            if content:
                temp_messages.append(
                    {
                        "role": "assistant",
                        "content": content,
                        "sources": list(pending_sources),
                        "tool_activity": list(pending_activity),
                    }
                )
                pending_sources = []
                pending_activity = []
    st.session_state["message_history"] = temp_messages
    st.rerun()
