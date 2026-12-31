from typing import Annotated, TypedDict

from langgraph.graph import MessagesState
from pydantic import Field

from app.schemas.rag import Chunk


class AgentState(MessagesState):
    """State of the main agent graph. Messages come from MessagesState."""

    summary: Annotated[str, Field(description="Summary of older messages the model no longer sees")]
    summarized: Annotated[int, Field(description="Number of messages covered by the summary")]
    retries: Annotated[int, Field(description="Grounding retries used for the current question, 0 or 1")]
    feedback: Annotated[str, Field(description="Unsupported claim from a failed check, passed to the retry")]


class CragState(TypedDict):
    """State of the corrective RAG subgraph."""

    question: Annotated[str, Field(description="Query first passed to rag_tool, used for grading and rewriting")]
    query: Annotated[str, Field(description="Query currently used for retrieval")]
    thread_id: Annotated[str, Field(description="Chat whose documents are searched")]
    chunks: Annotated[list[Chunk], Field(description="Chunks from the latest retrieval")]
    relevant: Annotated[list[Chunk], Field(description="Chunks that passed grading")]
    retried: Annotated[bool, Field(description="Whether the query was already rewritten")]
