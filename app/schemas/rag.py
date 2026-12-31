from typing import Annotated, TypedDict

from pydantic import BaseModel, Field


class Chunk(TypedDict):
    """One piece of an uploaded document."""

    source: Annotated[str, Field(description="File name the text came from")]
    page: Annotated[int, Field(description="Page number from 1, always 1 for DOCX, TXT and MD")]
    text: Annotated[str, Field(description="The chunk text")]


class RagArtifact(TypedDict):
    """Data rag_tool keeps alongside its text reply."""

    chunks: Annotated[list[Chunk], Field(description="Relevant chunks only, empty if none were found")]


class Grades(BaseModel):
    """Decide which document chunks help answer the request.

    Judge only the given text. A shared word alone does not make a chunk relevant.
    """

    relevant_ids: list[int] = Field(
        description="Numbers of the chunks that help answer the request, even partly, empty if none do"
    )


class Grounding(BaseModel):
    """Check whether an answer is supported by the evidence.

    Every name, number and factual claim must appear in or follow from the evidence.
    Do not use outside knowledge. Rewording, summaries and citations are fine.
    """

    supported: bool = Field(description="True if every claim in the answer is backed by the evidence")
    unsupported_claim: str = Field(
        default="", description="The first claim not backed by the evidence, or empty if all are backed"
    )


class RewrittenQuery(BaseModel):
    """A short search query with the same meaning as the request.

    Keep its key terms and add no new names, numbers or facts.
    """

    query: str = Field(description="A better document search query")
