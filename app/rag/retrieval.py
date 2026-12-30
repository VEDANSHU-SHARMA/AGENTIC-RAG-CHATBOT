from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from app.config import settings
from app.rag.ingestion import load_chunks


@lru_cache
def get_store():
    return Chroma(
        collection_name="documents",
        embedding_function=OllamaEmbeddings(model=settings.embed_model),
        persist_directory=str(settings.data_dir / "chroma"),
    )


def add_document(path, thread_id):
    path = Path(path)
    chunks = load_chunks(path)
    if not chunks:
        return 0

    store = get_store()

    old_data = store.get(where={"$and": [{"thread_id": thread_id}, {"source": path.name}]})
    old_ids = old_data["ids"]

    texts = []
    metadatas = []
    new_ids = []

    for index, (page, text) in enumerate(chunks):
        texts.append(text)
        metadatas.append({
            "thread_id": thread_id,
            "source": path.name,
            "page": page,
        })
        new_ids.append(f"{thread_id}:{path.name}:{index}")

    store.add_texts(texts=texts, metadatas=metadatas, ids=new_ids)

    extra_ids = set(old_ids) - set(new_ids)
    if extra_ids:
        store.delete(ids=list(extra_ids))

    return len(chunks)


def search(query, thread_id, k=4):
    store = get_store()
    return store.similarity_search(query, k=k, filter={"thread_id": thread_id})


def find_chunks(query, thread_id):
    return [
        {"source": d.metadata["source"], "page": d.metadata["page"], "text": d.page_content}
        for d in search(query, thread_id)
    ]


def all_chunks(thread_id, file_name=""):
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


def delete_chat_documents(thread_id):
    store = get_store()
    ids = store.get(where={"thread_id": thread_id})["ids"]
    if ids:
        store.delete(ids=ids)


def list_documents(thread_id):
    store = get_store()
    data = store.get(where={"thread_id": thread_id})

    file_names = set()
    for meta in data["metadatas"]:
        if meta and "source" in meta:
            file_names.add(meta["source"])

    return sorted(file_names)


def delete_document(file_name, thread_id):
    store = get_store()
    data = store.get(where={"$and": [{"thread_id": thread_id}, {"source": file_name}]})
    ids_to_delete = data["ids"]

    if ids_to_delete:
        store.delete(ids=ids_to_delete)

    return len(ids_to_delete)
