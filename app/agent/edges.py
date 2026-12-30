from langchain_core.messages import ToolMessage
from langgraph.graph import END

from app.agent.tools import DOCUMENT_TOOLS
from app.agent.utils import current_results
from app.schemas.state import AgentState


def after_chat(state: AgentState):
    if state["messages"][-1].tool_calls:
        return "tools"
    used_documents = any(
        m.name in DOCUMENT_TOOLS and m.artifact and m.artifact["chunks"] for m in current_results(state)
    )
    return "check" if used_documents else END


def after_check(state: AgentState):
    return "chat_node" if isinstance(state["messages"][-1], ToolMessage) else END
