"""Chroma vector store indexing, FlashRank reranking, and document management."""

from functools import lru_cache
from pathlib import Path

from flashrank import Ranker, RerankRequest
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from app.config import settings
from app.rag.analyze import describe_document
from app.rag.ingestion import load_chunks


@lru_cache
def get_store():
    """Return the cached Chroma vector store backed by Ollama embeddings."""
    return Chroma(
        collection_name="documents",
        embedding_function=OllamaEmbeddings(model=settings.embed_model),
        persist_directory=str(settings.data_dir / "chroma"),
    )


def add_document(path, thread_id):
    """Chunk, describe, and index a document for a chat thread.

    Replaces any previously indexed version with the same filename under `thread_id`
    and deletes leftover chunk IDs if the new file is shorter. The LLM-generated
    document description is stored on chunk `0` only to avoid duplicating metadata.

    Args:
        path: Local path to a supported file (`.pdf`, `.docx`, `.txt`, `.md`).
        thread_id: Chat thread ID used to isolate documents in Chroma.

    Returns:
        Number of indexed chunks, or `0` if the file produced no text.
    """
    path = Path(path)
    chunks = load_chunks(path)
    if not chunks:
        return 0

    store = get_store()

    old_data = store.get(where={"$and": [{"thread_id": thread_id}, {"source": path.name}]})
    old_ids = old_data["ids"]

    description = describe_document(chunks)
    texts = []
    metadatas = []
    new_ids = []

    for index, (page, text) in enumerate(chunks):
        texts.append(text)
        metadata = {
            "thread_id": thread_id,
            "source": path.name,
            "page": page,
        }
        if index == 0:
            metadata["description"] = description
        metadatas.append(metadata)
        new_ids.append(f"{thread_id}:{path.name}:{index}")

    store.add_texts(texts=texts, metadatas=metadatas, ids=new_ids)

    extra_ids = set(old_ids) - set(new_ids)
    if extra_ids:
        store.delete(ids=list(extra_ids))

    return len(chunks)


@lru_cache
def get_ranker():
    """Return the cached FlashRank cross-encoder reranker."""
    return Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=str(settings.data_dir / "models"))


def search(query, thread_id, k=4, fetch_k=10):
    """Run two-stage retrieval (Chroma vector search + FlashRank reranking).

    Args:
        query: Search query string.
        thread_id: Chat thread ID to filter Chroma results by.
        k: Maximum number of reranked documents to return.
        fetch_k: Number of initial vector candidates passed to FlashRank.

    Returns:
        Up to `k` LangChain `Document` objects ordered by reranker relevance.
    """
    docs = get_store().similarity_search(query, k=fetch_k, filter={"thread_id": thread_id})
    if not docs:
        return []
    passages = [{"id": i, "text": d.page_content} for i, d in enumerate(docs)]
    ranked = get_ranker().rerank(RerankRequest(query=query, passages=passages))
    return [docs[r["id"]] for r in ranked[:k]]


def find_chunks(query, thread_id):
    """Search and return reranked chunk dictionaries for a chat thread."""
    return [
        {"source": d.metadata["source"], "page": d.metadata["page"], "text": d.page_content}
        for d in search(query, thread_id)
    ]


def all_chunks(thread_id, file_name=""):
    """Return all indexed chunks for a chat thread in original order.

    Sorts by `(source, chunk_index)` using the numeric suffix of each Chroma ID
    (`{thread_id}:{source}:{index}`).

    Args:
        thread_id: Chat thread ID whose chunks to load.
        file_name: Optional case-insensitive substring filter on the file name.

    Returns:
        List of `{"source", "page", "text"}` dicts in document order.
    """
    data = get_store().get(where={"thread_id": thread_id})
    rows = sorted(
        zip(data["ids"], data["documents"], data["metadatas"]),
        key=lambda row: (row[2]["source"], int(row[0].rsplit(":", 1)[1])),
    )
    return [
        {"source": meta["source"], "page": meta["page"], "text": text}
        for _, text, meta in rows
        if file_name.lower() in meta["source"].lower()
    ]


def describe_documents(thread_id):
    """Return `{file_name: description}` for all documents indexed in a chat.

    Preserves any non-empty description across chunks so both new docs
    (description on chunk `0` only) and previously indexed docs work identically.
    """
    metadatas = get_store().get(where={"thread_id": thread_id})["metadatas"]
    descriptions = {}
    for m in metadatas:
        source = m["source"]
        about = m.get("description", "")
        if source not in descriptions or about:
            descriptions[source] = about
    return descriptions


def delete_chat_documents(thread_id):
    """Delete all indexed document chunks belonging to a chat thread."""
    store = get_store()
    ids = store.get(where={"thread_id": thread_id})["ids"]
    if ids:
        store.delete(ids=ids)


def list_documents(thread_id):
    """Return sorted unique file names indexed for a chat thread."""
    store = get_store()
    data = store.get(where={"thread_id": thread_id})

    file_names = set()
    for meta in data["metadatas"]:
        if meta and "source" in meta:
            file_names.add(meta["source"])

    return sorted(file_names)


def delete_document(file_name, thread_id):
    """Delete all indexed chunks for a specific file in a chat thread."""
    store = get_store()
    data = store.get(where={"$and": [{"thread_id": thread_id}, {"source": file_name}]})
    ids_to_delete = data["ids"]

    if ids_to_delete:
        store.delete(ids=ids_to_delete)

    return len(ids_to_delete)
