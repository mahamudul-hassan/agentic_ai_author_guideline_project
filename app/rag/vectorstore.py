"""
ChromaDB vector store operations for RAG.
Uses sentence-transformers for local embeddings (no API key needed).
"""
from __future__ import annotations
import os
from typing import List, Dict

CHROMA_DIR = os.getenv("CHROMA_DIR", "./data/chroma")


def _get_embedding_function():
    """Return a LangChain-compatible embedding function (local, no API key)."""
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to load sentence-transformers embeddings: {e}\n"
            "Make sure 'sentence-transformers' is installed."
        )


def get_vectorstore(collection_name: str = "journal_guidelines"):
    """Get or create a ChromaDB vector store."""
    from langchain_community.vectorstores import Chroma
    os.makedirs(CHROMA_DIR, exist_ok=True)
    embeddings = _get_embedding_function()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


def add_documents_to_store(
    texts: List[str],
    metadatas: List[Dict],
    collection_name: str = "journal_guidelines",
) -> None:
    """Add text chunks with metadata to the vector store."""
    from langchain_core.documents import Document
    vectorstore = get_vectorstore(collection_name)
    docs = [
        Document(page_content=t, metadata=m)
        for t, m in zip(texts, metadatas)
        if t.strip()
    ]
    if docs:
        vectorstore.add_documents(docs)


def similarity_search(
    query: str,
    collection_name: str = "journal_guidelines",
    k: int = 5,
) -> List[Dict]:
    """Return top-k relevant chunks for a query."""
    vectorstore = get_vectorstore(collection_name)
    results = vectorstore.similarity_search(query, k=k)
    return [{"content": doc.page_content, "metadata": doc.metadata} for doc in results]


def clear_collection(collection_name: str = "journal_guidelines") -> None:
    """Delete and recreate a collection."""
    try:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        client.delete_collection(collection_name)
    except Exception:
        pass
