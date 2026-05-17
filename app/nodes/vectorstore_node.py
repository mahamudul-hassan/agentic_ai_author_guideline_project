"""
Vector Store Node — chunks and indexes the final report and all page
summaries into ChromaDB for RAG-powered follow-up conversation.
"""
from __future__ import annotations
import json
import uuid
 
from app.graph.state import AppState
from app.tools.html_cleaner import chunk_text
from app.rag.vectorstore import add_documents_to_store, clear_collection
 
 
def vectorstore_node(state: AppState) -> dict:
    """Index all content into ChromaDB."""
    conversation_id = state.get("conversation_id", str(uuid.uuid4()))
    final_report    = state.get("final_report", "")
    page_summaries  = state.get("page_summaries", {})
    start_url       = state.get("start_url", "")
    log             = list(state.get("status_log", []))
    errors          = list(state.get("error_log", []))
 
    collection = f"conv_{conversation_id[:8]}"
    log.append(f"[VectorStore] Building index in collection: {collection}")
 
    try:
        clear_collection(collection)
 
        texts, metas = [], []
 
        if final_report:
            for chunk in chunk_text(final_report, max_chars=1500):
                if chunk.strip():
                    texts.append(chunk)
                    metas.append({"source": "final_report", "url": start_url, "type": "report"})
 
        for url, summary in page_summaries.items():
            text = json.dumps(summary, indent=2) if isinstance(summary, dict) else str(summary)
            for chunk in chunk_text(text, max_chars=1500):
                if chunk.strip():
                    texts.append(chunk)
                    metas.append({"source": "page_summary", "url": url, "type": "summary"})
 
        if texts:
            add_documents_to_store(texts, metas, collection_name=collection)
            log.append(f"[VectorStore] ✅ Indexed {len(texts)} chunks.")
        else:
            log.append("[VectorStore] ⚠️ No content to index.")
 
    except Exception as e:
        errors.append(f"[VectorStore] ❌ Indexing failed: {e}")
 
    return {
        "vector_store_ready": bool(final_report),
        "chroma_collection":  collection,
        "status_log":         log,
        "error_log":          errors,
    }