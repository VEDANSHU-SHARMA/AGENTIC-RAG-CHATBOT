"""Long-term user memory backed by a SQLite LangGraph store."""

import hashlib
import re
import sqlite3

from langchain_core.messages import HumanMessage
from langgraph.store.sqlite import SqliteStore

from app.config import settings
from app.prompts.system import MEMORY_PROMPT
from app.rag.grading import llm
from app.schemas.memory import UserFacts

NAMESPACE = ("memories",)
PERSONAL = re.compile(r"\b(i|i'm|i’m|my|me|remember)\b", re.IGNORECASE)

connection = sqlite3.connect(settings.data_dir / "memory.db", check_same_thread=False, isolation_level=None)
store = SqliteStore(connection)
store.setup()
extractor = llm.with_structured_output(UserFacts)


def list_memories():
    """Return all saved user facts mapped by their storage key."""
    return {item.key: item.value["fact"] for item in store.search(NAMESPACE, limit=50)}


def delete_memory(key):
    """Remove a single saved fact from the memory store by key."""
    store.delete(NAMESPACE, key)


def remember(message):
    """Extract and persist lasting personal facts from a user message.

    Skips extraction when `message` lacks first-person cues (`PERSONAL` regex).
    Facts are keyed by the SHA-1 hash of their lowercase text for deduplication.
    Structured-output failures or `None` results are ignored silently so chat turns
    are never interrupted.
    """
    if not PERSONAL.search(message):
        return
    known = "\n".join(list_memories().values()) or "none"
    try:
        result = extractor.invoke([MEMORY_PROMPT, HumanMessage(f"Already saved:\n{known}\n\nMessage:\n{message}")])
    except Exception:
        return
    if not result or not result.facts:
        return
    for fact in result.facts:
        fact = fact.strip()
        if fact:
            key = hashlib.sha1(fact.lower().encode()).hexdigest()
            store.put(NAMESPACE, key, {"fact": fact})
