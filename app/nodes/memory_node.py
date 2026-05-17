"""
Memory Node — saves the completed conversation to SQLite or MongoDB.
"""
from __future__ import annotations
import os
import uuid
from datetime import datetime
 
from app.graph.state import AppState
from app.memory.manager import get_memory_backend
 
_DEFAULT_SQLITE = os.getenv("SQLITE_DB", "./data/conversations.db")
 
 
def memory_save_node(state: AppState) -> dict:
    """Persist the current conversation."""
    conv_id = state.get("conversation_id") or str(uuid.uuid4())
    log     = list(state.get("status_log", []))
    errors  = list(state.get("error_log", []))
 
    backend_type = state.get("memory_backend", "sqlite")
    sqlite_path  = state.get("sqlite_path", _DEFAULT_SQLITE)
    mongo_uri    = state.get("mongo_uri", "")
    mongo_db     = state.get("mongo_db_name", "journal_agent")
 
    try:
        backend = get_memory_backend(
            backend=backend_type,
            sqlite_path=sqlite_path,
            mongo_uri=mongo_uri,
            mongo_db=mongo_db,
        )
 
        report_json = state.get("final_report_json", {})
        title = (
            report_json.get("title")
            or state.get("start_url", "Untitled Research")
        )
 
        conv_data = {
            "conversation_id": conv_id,
            "start_url":       state.get("start_url", ""),
            "title":           title,
            "created_at":      datetime.now().isoformat(),
            "final_report":    state.get("final_report", ""),
            "messages":        state.get("messages", []),
            "metadata": {
                "pages_crawled": len(state.get("visited_urls", [])),
                "model":         state.get("model_config", {}).get("provider", "ollama"),
                "collection":    state.get("chroma_collection", ""),
            },
        }
 
        backend.save_conversation(conv_data)
        log.append(f"[Memory] ✅ Saved conversation: {conv_id} ({backend_type})")
 
    except Exception as e:
        errors.append(f"[Memory] ❌ Save failed: {e}")
 
    return {
        "conversation_id": conv_id,
        "status_log":      log,
        "error_log":       errors,
    }