"""
RAG Chat node — pass-through placeholder.
Actual chat is handled by app/rag/chat.py called from the Streamlit UI.
This node is not wired into the main graph but kept for future extension.
"""
from app.graph.state import AppState
 
 
def rag_chat_node(state: AppState) -> dict:
    """Pass-through — chat is driven from the UI layer."""
    return {}
