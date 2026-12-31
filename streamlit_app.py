"""Streamlit frontend connected to the FastAPI backend."""

import json
import uuid
from pathlib import Path

import requests
import streamlit as st

from app.config import settings

API_URL = settings.api_url.rstrip("/")

NODE_LABELS = {
    "remember": "Checking memory...",
    "compress": "Summarizing earlier chat...",
    "chat_node": "Thinking...",
    "tools": "Running tools...",
    "check": "Verifying answer against documents...",
    "present_summary": "Preparing summary...",
}


def api_get(path, default):
    """Send a GET request to the FastAPI backend, returning `default` on failure."""
    try:
        response = requests.get(f"{API_URL}{path}", timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return default


def new_chat():
    """Start a fresh chat thread with a new UUID."""
    st.session_state.thread_id = str(uuid.uuid4())


def open_chat(thread_id):
    """Switch the active session to an existing chat thread."""
    st.session_state.thread_id = thread_id


def remove_chat(thread_id):
    """Delete a chat thread via the FastAPI backend."""
    try:
        requests.delete(f"{API_URL}/chats/{thread_id}", timeout=30).raise_for_status()
    except requests.RequestException as exc:
        st.error(f"Could not delete chat: {exc}")
        return
    if st.session_state.thread_id == thread_id:
        new_chat()


def remove_document(file_name, thread_id):
    """Delete a single document from a chat thread via the FastAPI backend."""
    try:
        requests.delete(f"{API_URL}/chats/{thread_id}/documents/{file_name}", timeout=30).raise_for_status()
    except requests.RequestException as exc:
        st.error(f"Could not delete {file_name}: {exc}")


def stream_chat(thread_id, question, status):
    """Stream tokens and live node status updates from `POST /chat/stream`."""
    with requests.post(
        f"{API_URL}/chat/stream",
        json={"thread_id": thread_id, "question": question},
        stream=True,
        timeout=300,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            event = json.loads(line)
            if event["type"] == "status":
                label = NODE_LABELS.get(event["node"])
                if label:
                    status.update(label=label)
            elif event["type"] == "token":
                yield event["content"]
            elif event["type"] == "error":
                raise RuntimeError(event["message"])


def forget_memory(key):
    """Delete a saved long-term memory fact via the FastAPI backend."""
    try:
        requests.delete(f"{API_URL}/memories/{key}", timeout=30).raise_for_status()
    except requests.RequestException as exc:
        st.error(f"Could not delete memory: {exc}")


if "thread_id" not in st.session_state:
    new_chat()

thread_id = st.session_state.thread_id

with st.sidebar:
    st.button("New chat", on_click=new_chat)
    files = st.file_uploader(
        "Documents", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True, key=f"files-{thread_id}"
    )
    if files:
        existing = api_get(f"/chats/{thread_id}/documents", {"documents": {}})["documents"]
        for file in files:
            safe_name = Path(file.name).name
            if safe_name in existing:
                continue
            try:
                with st.spinner(safe_name):
                    response = requests.post(
                        f"{API_URL}/chats/{thread_id}/documents",
                        files={"file": (safe_name, file.getvalue())},
                        timeout=300,
                    )
                    response.raise_for_status()
                    data = response.json()
            except requests.RequestException as exc:
                st.error(f"{safe_name}: {exc}")
                continue
            count = data.get("chunks")
            if data.get("status") == "already_indexed":
                continue
            if count:
                st.success(f"{safe_name}: {count} chunks")
            else:
                st.warning(f"{safe_name}: no text found")
    documents = api_get(f"/chats/{thread_id}/documents", {"documents": {}})["documents"]
    for name, about in documents.items():
        doc_column, del_doc_column = st.columns([3, 1])
        doc_column.caption(f"**{name}**: {about}" if about else name)
        del_doc_column.button(
            "🗑", key=f"del-doc-{thread_id}-{name}", on_click=remove_document, args=(name, thread_id)
        )
    st.subheader("Memory")
    memory_panel = st.container()
    st.subheader("Past chats")
    past_chats_panel = st.container()

st.title("Agentic RAG Assistant")

messages = api_get(f"/chats/{thread_id}/messages", {"messages": []})["messages"]
for message in messages:
    st.chat_message(message["role"]).markdown(message["content"])

if question := st.chat_input("Ask about your documents or use tools"):
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        status = st.status("Starting...", expanded=False)
        try:
            st.write_stream(stream_chat(thread_id, question, status))
            status.update(label="Done", state="complete")
        except Exception as exc:
            status.update(label="Error", state="error")
            st.error(
                f"Something went wrong. Check that FastAPI ({API_URL}) and Ollama are running.\n\n{exc}"
            )

memories = api_get("/memories", {"memories": {}})["memories"]
with memory_panel:
    for key, fact in memories.items():
        fact_column, forget_column = st.columns([3, 1])
        fact_column.caption(fact)
        forget_column.button("🗑", key=f"forget-{key}", on_click=forget_memory, args=(key,))

threads = api_get("/chats", {"threads": []})["threads"]
with past_chats_panel:
    for past in threads:
        name_column, delete_column = st.columns([3, 1])
        name_column.button(past[:8], key=past, on_click=open_chat, args=(past,))
        delete_column.button("🗑", key=f"delete-{past}", on_click=remove_chat, args=(past,))
