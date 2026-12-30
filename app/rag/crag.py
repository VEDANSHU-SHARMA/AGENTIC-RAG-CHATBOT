from langgraph.graph import END, START, StateGraph

from app.rag.grading import grade_chunks, rewrite_query
from app.rag.retrieval import find_chunks
from app.schemas.state import CragState


def retrieve_node(state: CragState):
    """Fetch the closest chunks for the current query from this chat's documents."""
    return {"chunks": find_chunks(state["query"], state["thread_id"])}


def grade_node(state: CragState):
    """Keep only the chunks relevant to the user's original question."""
    relevant = grade_chunks(state["question"], state["chunks"])
    return {"relevant": relevant}


def rewrite_node(state: CragState):
    """Rewrite the original question into a better search query, once."""
    return {"query": rewrite_query(state["question"]), "retried": True}


def after_grade(state: CragState):
    """Stop if chunks are relevant, nothing was retrieved or a retry was used; otherwise rewrite."""
    if state["relevant"] or state["retried"] or not state["chunks"]:
        return END
    return "rewrite"


builder = StateGraph(CragState)
builder.add_node("retrieve", retrieve_node)
builder.add_node("grade", grade_node)
builder.add_node("rewrite", rewrite_node)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "grade")
builder.add_conditional_edges("grade", after_grade, ["rewrite", END])
builder.add_edge("rewrite", "retrieve")
crag = builder.compile()


def corrective_search(question, thread_id):
    """Run the CRAG subgraph and return the relevant chunks, or an empty list."""
    state = {"question": question, "query": question, "thread_id": thread_id, "retried": False}
    return crag.invoke(state)["relevant"]
