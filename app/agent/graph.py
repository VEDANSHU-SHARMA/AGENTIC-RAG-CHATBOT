"""Main LangGraph assembly and optional Mermaid diagram export."""

from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from app.agent.edges import after_chat, after_check, after_tools
from app.agent.memory import checkpointer
from app.agent.nodes import chat_node, check_node, compress_node, present_summary_node, remember_node
from app.agent.tools import TOOLS
from app.rag.crag import crag
from app.schemas.state import AgentState

graph = StateGraph(AgentState)

graph.add_node("remember", remember_node)
graph.add_node("compress", compress_node)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", ToolNode(TOOLS))
graph.add_node("check", check_node)
graph.add_node("present_summary", present_summary_node)

graph.add_edge(START, "remember")
graph.add_edge("remember", "compress")
graph.add_edge("compress", "chat_node")
graph.add_conditional_edges("chat_node", after_chat, ["tools", "check", END])
graph.add_conditional_edges("tools", after_tools, ["present_summary", "chat_node"])
graph.add_edge("present_summary", END)
graph.add_conditional_edges("check", after_check, ["chat_node", END])

chatbot = graph.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    for name, compiled in (("AGent.png", chatbot), ("CRAG.png", crag)):
        png = compiled.get_graph().draw_mermaid_png(max_retries=5, retry_delay=2.0)
        with open(name, "wb") as f:
            f.write(png)
