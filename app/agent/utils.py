from langchain_core.messages import HumanMessage, ToolMessage


def current_results(state):
    results = []
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage):
            results.append(message)
    return results[::-1]
