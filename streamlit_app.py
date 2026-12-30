import shutil
import uuid
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent.graph import chatbot
from app.agent.tools import DOCUMENT_TOOLS
from app.config import settings
from app.agent.memory import delete_thread, list_threads
from app.rag.retrieval import add_document, delete_chat_documents, list_documents


def new_chat():
    st.session_state.thread_id = str(uuid.uuid4())


def open_chat(thread_id):
    st.session_state.thread_id = thread_id


def remove_chat(thread_id):
    delete_chat_documents(thread_id)
    shutil.rmtree(settings.data_dir / "uploads" / thread_id, ignore_errors=True)
    delete_thread(thread_id)
    if st.session_state.thread_id == thread_id:
        new_chat()


if "thread_id" not in st.session_state:
    new_chat()

thread_id = st.session_state.thread_id
config = {"configurable": {"thread_id": thread_id}}

with st.sidebar:
    st.button("New chat", on_click=new_chat)
    files = st.file_uploader(
        "Documents", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True, key=f"files-{thread_id}"
    )
    if files:
        folder = settings.data_dir / "uploads" / thread_id
        folder.mkdir(parents=True, exist_ok=True)
        indexed = list_documents(thread_id)
        for file in files:
            if Path(file.name).name in indexed:
                continue
            path = folder / Path(file.name).name
            path.write_bytes(file.getvalue())
            try:
                with st.spinner(file.name):
                    count = add_document(path, thread_id)
            except Exception as e:
                st.error(f"{file.name}: {e}")
                continue
            if count:
                st.success(f"{file.name}: {count} chunks")
            else:
                st.warning(f"{file.name}: no text found")
    for name in list_documents(thread_id):
        st.caption(name)
    st.subheader("Past chats")
    for past in list_threads():
        name_column, delete_column = st.columns([3, 1])
        name_column.button(past[:8], key=past, on_click=open_chat, args=(past,))
        delete_column.button("🗑", key=f"delete-{past}", on_click=remove_chat, args=(past,))

st.title("Agentic RAG Assistant")

for message in chatbot.get_state(config).values.get("messages", []):
    if isinstance(message, (HumanMessage, AIMessage)) and message.content:
        st.chat_message("user" if isinstance(message, HumanMessage) else "assistant").markdown(message.content)


def stream(question):
    uses_documents = False
    for chunk, metadata in chatbot.stream(
        {"messages": [HumanMessage(question)]}, config, stream_mode="messages"
    ):
        if isinstance(chunk, ToolMessage) and chunk.name in DOCUMENT_TOOLS:
            uses_documents = True
        elif not uses_documents and metadata["langgraph_node"] == "chat_node" and chunk.content:
            yield chunk.content
    if uses_documents:
        yield chatbot.get_state(config).values["messages"][-1].content


if question := st.chat_input("Ask about your documents or use tools"):
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"), st.spinner("Thinking"):
        try:
            st.write_stream(stream(question))
        except Exception as e:
            st.error(f"Something went wrong. Check that Ollama is running, then try again.\n\n{e}")
