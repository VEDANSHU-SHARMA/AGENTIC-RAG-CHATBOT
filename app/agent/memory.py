import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from app.config import settings

connection = sqlite3.connect(settings.data_dir / "chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(connection)
checkpointer.setup()


def delete_thread(thread_id):
    checkpointer.delete_thread(thread_id)


def list_threads():
    seen_threads = []
    for checkpoint in checkpointer.list(None):
        thread_id = checkpoint.config.get("configurable", {}).get("thread_id")
        if thread_id and thread_id not in seen_threads:
            seen_threads.append(thread_id)
    return seen_threads
