"""Chunk grouping and sequential summarization for uploaded documents."""

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from app.config import settings
from app.prompts.system import SUMMARY_PROMPT
from app.rag.grading import format_chunks

GROUP_SIZE = 12000
MAX_SUMMARY_TOKENS = 512

summary_llm = ChatOllama(
    model=settings.llm_model,
    temperature=0,
    num_ctx=settings.num_ctx,
    num_predict=MAX_SUMMARY_TOKENS,
    reasoning=False,
)


def group_chunks(chunks):
    """Batch chunks by file without exceeding GROUP_SIZE characters per group."""
    groups, size = [], 0
    for chunk in chunks:
        length = len(chunk["text"])
        new_file = groups and groups[-1][0]["source"] != chunk["source"]
        if not groups or new_file or size + length > GROUP_SIZE:
            groups.append([])
            size = 0
        groups[-1].append(chunk)
        size += length
    return groups


def summarize_chunks(chunks):
    """Summarize each grouped batch of chunks in order and join the bullet lists."""
    return "\n\n".join(
        summary_llm.invoke([SUMMARY_PROMPT, HumanMessage(format_chunks(group))]).content.strip()
        for group in group_chunks(chunks)
    )
