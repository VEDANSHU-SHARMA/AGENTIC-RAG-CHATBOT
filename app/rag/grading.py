"""LLM-based chunk grading, query rewriting, and answer grounding checks."""

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from app.config import settings
from app.prompts.system import GRADE_PROMPT, GROUNDING_PROMPT, REWRITE_PROMPT
from app.schemas.rag import Grades, Grounding, RewrittenQuery

llm = ChatOllama(model=settings.llm_model, temperature=0, num_ctx=settings.num_ctx, reasoning=False)
grader = llm.with_structured_output(Grades)
rewriter = llm.with_structured_output(RewrittenQuery)
grounder = llm.with_structured_output(Grounding)


def format_chunks(chunks):
    """Format retrieved chunks with [source, page] citations for LLM prompts."""
    return "\n\n".join(f"[{c['source']}, page {c['page']}]\n{c['text']}" for c in chunks)


def grade_chunks(query, chunks):
    """Filter retrieved chunks to those relevant to the query.

    Chunks are presented to the LLM with 1-based numbering. Returns an empty list
    if `chunks` is empty, the LLM call raises, or structured output parses as `None`.
    """
    if not chunks:
        return []
    texts = "\n\n".join(f"Chunk {i}:\n{c['text']}" for i, c in enumerate(chunks, 1))
    try:
        result = grader.invoke([GRADE_PROMPT, HumanMessage(f"Request: {query}\n\n{texts}")])
    except Exception:
        return []
    if not result:
        return []
    return [c for i, c in enumerate(chunks, 1) if i in result.relevant_ids]


def check_grounding(answer, evidence):
    """Check whether every factual claim in `answer` is backed by `evidence`.

    Fails open (`Grounding(supported=True)`) if the structured LLM call fails or
    returns `None`, avoiding unnecessary retries or blocked responses on parse errors.
    """
    try:
        result = grounder.invoke(
            [GROUNDING_PROMPT, HumanMessage(f"Evidence:\n{evidence}\n\nAnswer:\n{answer}")]
        )
    except Exception:
        return Grounding(supported=True)
    return result if result is not None else Grounding(supported=True)


def rewrite_query(query):
    """Rewrite a user query into a tighter search query for CRAG retry.

    Falls back to the original `query` if the structured LLM call fails, returns
    `None`, or produces an empty string.
    """
    try:
        result = rewriter.invoke([REWRITE_PROMPT, HumanMessage(query)])
    except Exception:
        return query
    return result.query.strip() if result and result.query.strip() else query
