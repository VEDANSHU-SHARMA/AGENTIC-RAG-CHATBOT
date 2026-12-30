from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_ollama import ChatOllama

from app.agent.tools import TOOLS
from app.agent.utils import current_results
from app.config import settings
from app.prompts.system import agent_prompt
from app.rag.grading import check_grounding
from app.schemas.state import AgentState

NOT_VERIFIED = "I couldn't verify an answer from your documents. Try asking more specifically."

llm = ChatOllama(model=settings.llm_model, temperature=0, num_ctx=settings.num_ctx).bind_tools(TOOLS)


def chat_node(state: AgentState):
    new_question = isinstance(state["messages"][-1], HumanMessage)
    feedback = "" if new_question else state.get("feedback", "")
    result = {"messages": [llm.invoke([agent_prompt(feedback), *state["messages"]])]}
    if new_question:
        result.update(retries=0, feedback="")
    return result


def check_node(state: AgentState):
    answer = state["messages"][-1]
    evidence = "\n\n".join(m.content for m in current_results(state))
    result = check_grounding(answer.content, evidence)
    if result.supported:
        return {"feedback": ""}
    if state.get("retries", 0):
        return {"messages": [AIMessage(content=NOT_VERIFIED, id=answer.id)]}
    return {
        "messages": [RemoveMessage(id=answer.id)],
        "retries": 1,
        "feedback": result.unsupported_claim or "unknown",
    }
