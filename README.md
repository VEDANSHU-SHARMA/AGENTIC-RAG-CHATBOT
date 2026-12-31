# Agentic RAG Assistant

A local Agentic RAG chatbot built with LangGraph, LangChain, Ollama, Chroma, FlashRank, SQLite, FastAPI, and Streamlit.

## Features

- **Corrective RAG (CRAG):** Retrieves document chunks from Chroma, reranks with FlashRank (`ms-marco-MiniLM-L-12-v2`), grades relevance, and rewrites the query once if needed.
- **Grounding Check:** Verifies document-based answers against retrieved evidence and retries once when an unsupported claim is detected.
- **Document Summarization:** Summarizes uploaded `.pdf`, `.docx`, `.txt`, and `.md` files in order using bounded chunks (`GROUP_SIZE=12000`, `MAX_SUMMARY_TOKENS=512`).
- **Short-Term & Long-Term Memory:** Persists chat history in `data/chatbot.db` (with automatic history compression) and extracted user facts in `data/memory.db`.
- **Built-in Tools:** DuckDuckGo web search (`ddgs`), calculator, and stock price lookup (Alpha Vantage with web search fallback).
- **FastAPI Backend + Streamlit Frontend:** Cleanly separates HTTP endpoints (`app/api/`) from the streaming UI (`streamlit_app.py`).

## Setup

1. Install dependencies (using `uv`):
   ```bash
   uv sync
   ```
2. Copy `.env.example` to `.env` and adjust as needed:
   ```bash
   cp .env.example .env
   ```
3. Ensure Ollama is running with the configured models pulled:
   ```bash
   ollama pull qwen3.5:9b
   ollama pull qwen3-embedding:0.6b
   ```
4. Start the FastAPI backend (Terminal 1 — Swagger docs at `http://localhost:8000/docs`):
   ```bash
   uv run uvicorn app.api.main:app --reload
   ```
5. Start the Streamlit frontend (Terminal 2):
   ```bash
   uv run streamlit run streamlit_app.py
   ```
