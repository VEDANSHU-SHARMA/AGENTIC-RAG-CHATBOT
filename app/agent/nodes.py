"""Graph nodes for the main agent workflow."""

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_ollama import ChatOllama

from app.agent.history import compress, model_view
from app.agent.long_term import list_memories, remember
from app.agent.tools import TOOLS
from app.agent.utils import current_results
from app.config import settings
from app.prompts.system import agent_prompt
from app.rag.grading import check_grounding
from app.rag.retrieval import describe_documents
from app.schemas.state import AgentState

NOT_VERIFIED = "I couldn't verify an answer from your documents. Try asking more specifically."

llm = ChatOllama(
    model=settings.llm_model, temperature=0, num_ctx=settings.num_ctx, reasoning=False
).bind_tools(TOOLS)


def remember_node(state: AgentState):
    """Extract and store any lasting user facts from the latest message."""
    remember(state["messages"][-1].content)
    return {}


def compress_node(state: AgentState):
    """Compress older conversation turns into a running summary when needed."""
    return compress(state)


def chat_node(state: AgentState, config):
    """Invoke the tool-bound LLM with active context and retry feedback.

    On a new `HumanMessage`, resets `retries` and `feedback` and appends a short note
    naming uploaded documents so the model invokes document tools directly instead of
    asking the user which file they mean.
    """
    new_question = isinstance(state["messages"][-1], HumanMessage)
    feedback = "" if new_question else state.get("feedback", "")
    documents = describe_documents(config["configurable"]["thread_id"])
    messages = model_view(state)
    if new_question and documents:
        note = (
            f"(Uploaded in this chat: {', '.join(documents)}. If this question could be about these files, "
            "call a document tool now. Do not ask which document.)"
        )
        messages[-1] = HumanMessage(f"{messages[-1].content}\n\n{note}")
    prompt = agent_prompt(feedback, documents, list_memories().values(), state.get("summary", ""))
    result = {"messages": [llm.invoke([prompt, *messages])]}
    if new_question:
        result.update(retries=0, feedback="")
    return result


def present_summary_node(state: AgentState):
    """Emit the document summary directly as the assistant message."""
    result = state["messages"][-1]
    return {
        "messages": [
            result.model_copy(update={"content": "Summary shown to the user."}),
            AIMessage(content=result.content),
        ]
    }


def check_node(state: AgentState):
    """Verify the assistant answer against current tool results and saved memories.

    On the first failure, removes the unsupported `AIMessage` and stores the flagged
    claim in `feedback` so `after_check` routes back to `chat_node` for one retry.
    If the retry also fails, replaces the answer with `NOT_VERIFIED`.
    """
    answer = state["messages"][-1]
    evidence = "\n\n".join(m.content for m in current_results(state))
    facts = "\n".join(list_memories().values())
    if facts:
        evidence += f"\n\nFacts about the user:\n{facts}"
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
