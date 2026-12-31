"""Conversation history trimming and rolling summarization."""

from langchain_core.messages import HumanMessage, ToolMessage

from app.config import settings
from app.prompts.system import HISTORY_PROMPT
from app.rag.grading import llm

OLD_RESULT_LIMIT = 500
KEPT_TURNS = 2


def model_view(state):
    """Return unsummarized messages with pre-turn tool outputs truncated.

    Slices starting at `state["summarized"]` and caps any `ToolMessage` before the
    latest `HumanMessage` at `OLD_RESULT_LIMIT` characters, appending ` [truncated]`.
    """
    messages = state["messages"][state.get("summarized", 0):]
    current = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    return [
        m.model_copy(update={"content": m.content[:OLD_RESULT_LIMIT] + " [truncated]"})
        if isinstance(m, ToolMessage) and i < current and len(m.content) > OLD_RESULT_LIMIT
        else m
        for i, m in enumerate(messages)
    ]


def compress(state):
    """Fold older conversation turns into a running summary when history is too large.

    No-ops when the visible history fits within `settings.history_limit` or has at most
    `KEPT_TURNS` unsummarized user turns.

    Returns:
        State update `{"summary": str, "summarized": int}`, or `{}` when unchanged.
    """
    if sum(len(str(m.content)) for m in model_view(state)) <= settings.history_limit:
        return {}
    start = state.get("summarized", 0)
    messages = state["messages"]
    turns = [i for i in range(start, len(messages)) if isinstance(messages[i], HumanMessage)]
    if len(turns) <= KEPT_TURNS:
        return {}
    cut = turns[-KEPT_TURNS]
    text = "\n".join(f"{m.type}: {str(m.content)[:1500]}" for m in messages[start:cut] if m.content)
    previous = state.get("summary", "") or "none"
    summary = llm.invoke(
        [HISTORY_PROMPT, HumanMessage(f"Previous summary:\n{previous}\n\nNew messages:\n{text[-12000:]}")]
    ).content.strip()
    return {"summary": summary, "summarized": cut}
