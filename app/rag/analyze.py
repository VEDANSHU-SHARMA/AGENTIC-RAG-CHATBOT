"""Lightweight document description generator used during ingestion."""

from langchain_core.messages import HumanMessage

from app.prompts.system import DESCRIBE_PROMPT
from app.rag.grading import llm

SAMPLE_SIZE = 4000


def describe_document(chunks):
    """Generate a short description from the opening text of a document's chunks."""
    sample = "\n".join(text for _, text in chunks)[:SAMPLE_SIZE]
    return llm.invoke([DESCRIBE_PROMPT, HumanMessage(sample)]).content.strip()
