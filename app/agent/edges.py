"""Conditional edge routers for the main agent LangGraph."""

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END

from app.agent.tools import DOCUMENT_TOOLS, summarize_documents
from app.agent.utils import current_results
from app.schemas.state import AgentState


def after_chat(state: AgentState):
    """Route after `chat_node`: tool execution, grounding check, or end.

    Sends the turn to `check` only when the assistant answered directly and at least
    one document tool in the current turn returned non-empty chunks.
    """
    if state["messages"][-1].tool_calls:
        return "tools"
    used_documents = any(
        m.name in DOCUMENT_TOOLS and m.artifact and m.artifact["chunks"] for m in current_results(state)
    )
    return "check" if used_documents else END


def after_tools(state: AgentState):
    """Route to `present_summary` only for a standalone `summarize_documents` call.

    Checks the preceding `AIMessage` explicitly so multi-tool turns always return to
    `chat_node` to synthesize all tool outputs together.
    """
    results = current_results(state)
    last_ai = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
    only_summary = (
        len(getattr(last_ai, "tool_calls", [])) == 1
        and len(results) == 1
        and results[0].name == summarize_documents.name
        and results[0].artifact
        and results[0].artifact["chunks"]
    )
    return "present_summary" if only_summary else "chat_node"


def after_check(state: AgentState):
    """Retry chat_node when check_node removed the answer, otherwise finish."""
    return "chat_node" if isinstance(state["messages"][-1], ToolMessage) else END
