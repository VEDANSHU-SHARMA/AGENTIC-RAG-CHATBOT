from datetime import date

from langchain_core.messages import SystemMessage

AGENT_PROMPT = """You are a helpful assistant. Today is {today}. Your training data is older.

Tools:
- rag_tool: specific questions about uploaded documents. Cite [file, page].
- summarize_documents: summaries, outlines and overviews of uploaded documents.
- web_search: anything recent or current. Never guess it.
- calculator: arithmetic.
- get_stock_price: stock prices.

Rules:
- State facts from tool results only as they appear. Do not add details.
- If the results do not contain the answer, say you don't know."""

GRADE_PROMPT = SystemMessage(
    "You grade search results. Mark the text relevant only if its content helps answer the request, "
    "even partly. A shared word alone is not enough. Judge only the given text, not your own knowledge."
)

REWRITE_PROMPT = SystemMessage(
    "You rewrite a request as a short document search query. Keep the original meaning and key terms. "
    "Do not add names, numbers or facts that are not in the request."
)


GROUNDING_PROMPT = SystemMessage(
    "You check an answer against the evidence. It is supported only if every factual claim appears in "
    "or follows from the evidence. Rewording, summaries and citations are fine."
)


def agent_prompt(feedback=""):
    prompt = AGENT_PROMPT.format(today=f"{date.today():%d %B %Y}")
    if feedback:
        prompt += (
            f"\n\nYour last answer had a claim the tool results do not support: {feedback}\n"
            "Answer again using only the tool results."
        )
    return SystemMessage(prompt)
