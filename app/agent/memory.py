"""Short-term conversation checkpoint persistence in SQLite."""

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from app.config import settings

connection = sqlite3.connect(settings.data_dir / "chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(connection)
checkpointer.setup()


def delete_thread(thread_id):
    """Delete all saved checkpoints for the given chat thread."""
    checkpointer.delete_thread(thread_id)


def list_threads():
    """Return distinct chat thread IDs ordered from newest to oldest."""
    rows = connection.execute("SELECT DISTINCT thread_id FROM checkpoints ORDER BY rowid DESC").fetchall()
    return [row[0] for row in rows if row[0]]
