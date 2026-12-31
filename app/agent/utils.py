"""Helper utilities for inspecting agent graph state."""

from langchain_core.messages import HumanMessage, ToolMessage


def current_results(state):
    """Return ToolMessages produced during the current user turn in chronological order."""
    results = []
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage):
            results.append(message)
    return results[::-1]
