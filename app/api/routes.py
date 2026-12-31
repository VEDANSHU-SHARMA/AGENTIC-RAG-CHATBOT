"""HTTP route handlers wrapping the Agentic RAG graph, documents, and memory."""

import json
import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent.graph import chatbot
from app.agent.long_term import delete_memory, list_memories
from app.agent.memory import delete_thread, list_threads
from app.agent.tools import DOCUMENT_TOOLS
from app.api.schemas import ChatRequest, ChatResponse
from app.config import settings
from app.rag.retrieval import (
    add_document,
    delete_chat_documents,
    delete_document,
    describe_documents,
    list_documents,
)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

router = APIRouter()


@router.get("/health")
def health():
    """Return service status and the active Ollama model names."""
    return {
        "status": "ok",
        "llm_model": settings.llm_model,
        "embed_model": settings.embed_model,
    }


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Run one turn of the LangGraph agent for `thread_id` and return the final answer."""
    config = {"configurable": {"thread_id": request.thread_id}}
    result = chatbot.invoke({"messages": [HumanMessage(request.question)]}, config)
    answer = next(
        (m.content for m in reversed(result["messages"]) if isinstance(m, AIMessage) and m.content),
        "",
    )
    return ChatResponse(thread_id=request.thread_id, answer=answer)


@router.post("/chat/stream")
def chat_stream(request: ChatRequest):
    """Stream node status updates and response tokens as newline-delimited JSON.

    Non-document replies stream token by token while skipping chunks that carry
    tool calls. When a document tool returns non-empty chunks, the answer is
    buffered until `check_node` completes so unverified text is never emitted.
    """
    config = {"configurable": {"thread_id": request.thread_id}}

    def event_generator():
        uses_documents = False
        last_node = None
        try:
            for chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(request.question)]}, config, stream_mode="messages"
            ):
                node = metadata.get("langgraph_node")
                if node and node != last_node:
                    yield json.dumps({"type": "status", "node": node}) + "\n"
                    last_node = node
                if (
                    isinstance(chunk, ToolMessage)
                    and chunk.name in DOCUMENT_TOOLS
                    and chunk.artifact
                    and chunk.artifact.get("chunks")
                ):
                    uses_documents = True
                elif (
                    not uses_documents
                    and node == "chat_node"
                    and not getattr(chunk, "tool_call_chunks", None)
                    and not getattr(chunk, "tool_calls", None)
                    and chunk.content
                ):
                    yield json.dumps({"type": "token", "content": chunk.content}) + "\n"
            if uses_documents:
                final_answer = chatbot.get_state(config).values["messages"][-1].content
                yield json.dumps({"type": "token", "content": final_answer}) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "message": str(exc)}) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


@router.get("/chats")
def get_chats():
    """List saved chat thread IDs ordered from newest to oldest."""
    return {"threads": list_threads()}


@router.get("/chats/{thread_id}/messages")
def get_chat_messages(thread_id: str):
    """Return visible user and assistant messages for a chat thread."""
    config = {"configurable": {"thread_id": thread_id}}
    messages = chatbot.get_state(config).values.get("messages", [])
    return {
        "thread_id": thread_id,
        "messages": [
            {
                "role": "user" if isinstance(m, HumanMessage) else "assistant",
                "content": m.content,
            }
            for m in messages
            if isinstance(m, (HumanMessage, AIMessage)) and m.content
        ],
    }


@router.delete("/chats/{thread_id}")
def remove_chat(thread_id: str):
    """Delete a chat thread along with its indexed documents and uploaded files."""
    delete_chat_documents(thread_id)
    shutil.rmtree(settings.data_dir / "uploads" / thread_id, ignore_errors=True)
    delete_thread(thread_id)
    return {"deleted": thread_id}


@router.get("/chats/{thread_id}/documents")
def get_documents(thread_id: str):
    """Return indexed filenames and descriptions for a chat thread."""
    return {"documents": describe_documents(thread_id)}


@router.post("/chats/{thread_id}/documents")
def upload_document(thread_id: str, file: UploadFile):
    """Upload, chunk, and index a document for a chat thread.

    Raises:
        HTTPException: 400 if the file extension is not supported.
    """
    file_name = Path(file.filename or "").name
    if not file_name or Path(file_name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )
    if file_name in list_documents(thread_id):
        return {"file_name": file_name, "status": "already_indexed"}

    folder = settings.data_dir / "uploads" / thread_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / file_name
    path.write_bytes(file.file.read())

    chunks = add_document(path, thread_id)
    return {"file_name": file_name, "chunks": chunks}


@router.delete("/chats/{thread_id}/documents/{file_name}")
def remove_document(thread_id: str, file_name: str):
    """Delete a single document from Chroma and the thread's upload directory."""
    safe_name = Path(file_name).name
    deleted_chunks = delete_document(safe_name, thread_id)
    (settings.data_dir / "uploads" / thread_id / safe_name).unlink(missing_ok=True)
    return {"file_name": safe_name, "deleted_chunks": deleted_chunks}


@router.get("/memories")
def get_memories():
    """Return all saved long-term user facts keyed by their storage hash."""
    return {"memories": list_memories()}


@router.delete("/memories/{key}")
def remove_memory(key: str):
    """Delete a single saved fact from long-term memory by key."""
    delete_memory(key)
    return {"deleted": key}
