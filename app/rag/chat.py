"""
RAG-powered conversational agent for follow-up Q&A after research.
"""
from __future__ import annotations
from typing import List, Dict

from app.llm.router import get_llm
from app.rag.vectorstore import similarity_search


_SYSTEM_PROMPT = """You are an expert research assistant specializing in academic journal \
author guidelines. You have been given a detailed summary of a journal's author guidelines \
that was extracted from the journal's official website.

Answer the user's question accurately and concisely based ONLY on the provided context.
If the answer is not in the context, say so clearly — do not fabricate information.
Always cite which section/topic the information comes from when possible.

Context from journal guidelines:
{context}
"""


def chat_with_agent(
    question: str,
    conversation_history: List[Dict],
    model_config: dict,
    collection_name: str = "journal_guidelines",
    final_report: str = "",
) -> str:
    """
    Answer a question about the journal guidelines using RAG.

    Args:
        question            : user's question
        conversation_history: list of {"role": str, "content": str}
        model_config        : LLM configuration dict
        collection_name     : ChromaDB collection to search
        final_report        : full text of final report as fallback context
    """
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

    # Retrieve relevant chunks
    try:
        chunks = similarity_search(question, collection_name=collection_name, k=6)
        context = "\n\n---\n\n".join(c["content"] for c in chunks)
    except Exception:
        context = ""

    # Fall back to final report if vector store is empty
    if not context and final_report:
        context = final_report[:6000]

    if not context:
        context = "No specific context available. Please run research first."

    llm = get_llm(model_config)

    # Build message list
    messages = [SystemMessage(content=_SYSTEM_PROMPT.format(context=context))]

    # Add conversation history (last 6 turns to keep within token budget)
    for msg in conversation_history[-12:]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        else:
            messages.append(AIMessage(content=msg["content"]))

    messages.append(HumanMessage(content=question))

    try:
        response = llm.invoke(messages)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        return f"Error generating response: {e}"
