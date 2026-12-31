"""Document loading and recursive text chunking for PDF, DOCX, TXT, and MD files."""

from functools import partial
from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader, PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

LOADERS = {
    ".pdf": PyMuPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": partial(TextLoader, encoding="utf-8"),
    ".md": partial(TextLoader, encoding="utf-8"),
}


def load_chunks(path):
    """Load and split a supported document into chunk tuples.

    Supports `.pdf`, `.docx`, `.txt`, and `.md` (UTF-8), using `settings.chunk_size`
    and `settings.chunk_overlap`.

    Args:
        path: Local file path to load.

    Returns:
        List of `(page_number, chunk_text)` tuples with 1-based page numbers
        (always `1` for formats without page metadata).

    Raises:
        ValueError: If the file extension is not in `LOADERS`.
    """
    path = Path(path)
    loader = LOADERS.get(path.suffix.lower())
    if not loader:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    chunks = splitter.split_documents(loader(str(path)).load())
    return [(doc.metadata.get("page", 0) + 1, doc.page_content) for doc in chunks]
