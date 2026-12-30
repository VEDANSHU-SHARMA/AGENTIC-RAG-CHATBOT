import operator

import requests
from ddgs import DDGS
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.config import settings
from app.rag.crag import corrective_search
from app.rag.grading import format_chunks
from app.rag.retrieval import all_chunks
from app.schemas.rag import RagArtifact

NOT_FOUND = "No relevant information found in the uploaded documents."
SUMMARY_LIMIT = 20000

OPERATIONS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
}


@tool(response_format="content_and_artifact")
def rag_tool(query: str, config: RunnableConfig):
    """Search the documents the user uploaded in this chat.

    Use for any question about an uploaded file, PDF, notes or syllabus.
    Do not use for general knowledge or current events.
    Answer only from the returned text and cite [file, page].
    If nothing relevant is returned, say it was not found. Do not guess.

    Args:
        query: A specific search query that keeps the user's key terms.
    """
    thread_id = config.get("configurable", {}).get("thread_id", "default")
    chunks = corrective_search(query, thread_id)
    content = format_chunks(chunks) if chunks else NOT_FOUND
    return content, RagArtifact(chunks=chunks)


@tool(response_format="content_and_artifact")
def summarize_documents(config: RunnableConfig, file_name: str = ""):
    """Read the uploaded documents as a whole to summarise or outline them.

    Use for requests like "summarise this", "what is this document about" or "list all topics".
    Use rag_tool instead for a specific fact. Cover every module or section in order. Summarise only the returned text and cite [file, page].

    Args:
        file_name: Part of a file name to limit the summary to one file, or empty for all files.
    """
    chunks = all_chunks(config["configurable"]["thread_id"], file_name)
    if not chunks:
        return NOT_FOUND, RagArtifact(chunks=[])
    total = sum(len(c["text"]) for c in chunks)
    count = min(len(chunks), max(1, len(chunks) * SUMMARY_LIMIT // total))
    selected = [chunks[i * len(chunks) // count] for i in range(count)]
    content = format_chunks(selected)
    if count < len(chunks):
        content = "Only part of the document is shown, say so in the summary.\n\n" + content
    return content, RagArtifact(chunks=selected)


@tool
def web_search(query: str) -> str:
    """Search the web for current information and recent news.

    Use for anything recent or that may have changed.
    Include the word "news" or "latest" in the query to get news results.
    Do not use for questions about uploaded documents.
    Report only what the results say and include their links.

    Args:
        query: A short, specific search query.
    """
    try:
        ddgs = DDGS()
        # Agar query mein 'news' ya 'latest' ho toh news search use karo
        if "news" in query.lower() or "latest" in query.lower():
            results = ddgs.news(query, region="in-en", max_results=5)
        else:
            results = ddgs.text(query, region="in-en", max_results=5)

        if not results:
            return "No search results found."

        formatted = []
        for item in results:
            title = item.get("title", "")
            link = item.get("url") or item.get("href", "")
            snippet = item.get("body", "")
            formatted.append(f"{title}\n{link}\n{snippet}")

        return "\n\n".join(formatted)
    except Exception as e:
        return f"Search failed: {e}"



@tool
def calculator(first_num: float, second_num: float, operation: str) -> str:
    """Calculate with two numbers. Use for arithmetic instead of working it out yourself.

    Args:
        first_num: The first number.
        second_num: The second number.
        operation: Exactly one of add, sub, mul, div.
    """
    if operation not in OPERATIONS:
        return f"Unsupported operation: {operation}"
    if operation == "div" and second_num == 0:
        return "Division by zero is not allowed"

    math_func = OPERATIONS[operation]
    result = math_func(first_num, second_num)
    return str(result)


@tool
def get_stock_price(symbol: str) -> str:
    """Get the latest available price of a stock. Never state a price without calling this.

    Say when the result is unverified, and do not add a currency that is not given.

    Args:
        symbol: Ticker symbol such as AAPL or TSLA, not the company name.
    """
    symbol = symbol.strip().upper()
    api_key = settings.alpha_vantage_api_key.strip()

    if api_key and api_key.lower() != "demo":
        try:
            response = requests.get(
                "https://www.alphavantage.co/query",
                params={"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": api_key},
                timeout=10,
            )
            quote = response.json().get("Global Quote")
            if quote:
                price = quote.get("05. price", "N/A")
                change = quote.get("10. change percent", "N/A")
                day = quote.get("07. latest trading day", "N/A")
                return f"{symbol} price: {price} ({change}) on {day}, in the exchange's currency"
        except (requests.RequestException, ValueError):
            pass

    results = web_search.invoke(f"{symbol} stock price today")
    return f"Unverified web results, the price may be outdated:\n\n{results}"


TOOLS = [rag_tool, summarize_documents, web_search, calculator, get_stock_price]
DOCUMENT_TOOLS = (rag_tool.name, summarize_documents.name)
