from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from app.config import settings
from app.prompts.system import GRADE_PROMPT, GROUNDING_PROMPT, REWRITE_PROMPT
from app.schemas.rag import Grade, Grounding, RewrittenQuery

llm = ChatOllama(model=settings.llm_model, temperature=0, num_ctx=settings.num_ctx)
grader = llm.with_structured_output(Grade)
rewriter = llm.with_structured_output(RewrittenQuery)
grounder = llm.with_structured_output(Grounding)


def format_chunks(chunks):
    return "\n\n".join(f"[{c['source']}, page {c['page']}]\n{c['text']}" for c in chunks)


def grade_chunks(query, chunks):
    return [
        c for c in chunks
        if grader.invoke(
            [GRADE_PROMPT, HumanMessage(f"Request: {query}\n\nText:\n{c['text']}")]
        ).relevant
    ]


def check_grounding(answer, evidence):
    return grounder.invoke(
        [GROUNDING_PROMPT, HumanMessage(f"Evidence:\n{evidence}\n\nAnswer:\n{answer}")]
    )


def rewrite_query(query):
    return rewriter.invoke([REWRITE_PROMPT, HumanMessage(query)]).query
