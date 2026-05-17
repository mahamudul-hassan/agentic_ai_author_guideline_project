"""
LangGraph state definition for the Author Guideline Agent.

AppState is a TypedDict that flows through every node in the graph.
All fields use Optional / default-safe types so nodes can call
state.get("field", default) without KeyError.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict


class AppState(TypedDict, total=False):
    # ── Input / configuration ─────────────────────────────────────────────────
    start_url:          str           # The journal author-guideline URL to crawl
    model_config:       Dict[str, Any]  # Provider, model, api_key, base_url, temperature
    conversation_id:    str           # Unique ID for this research session
    memory_backend:     str           # "sqlite" | "mongodb"
    sqlite_path:        str           # Path to SQLite conversations DB
    mongo_uri:          str           # MongoDB connection URI (if used)
    mongo_db_name:      str           # MongoDB database name

    # ── Planner outputs ───────────────────────────────────────────────────────
    allowed_domain:     str           # Domain restriction derived from start_url
    relevant_keywords:  List[str]     # Keywords to guide link relevance scoring

    # ── Crawl queue & tracking ────────────────────────────────────────────────
    url_queue:          List[Dict[str, Any]]  # [{"url": ..., "depth": int}, ...]
    visited_urls:       List[str]     # URLs already crawled (dedup guard)
    failed_urls:        List[str]     # URLs that failed crawling
    current_url:        str           # URL currently being processed
    current_depth:      int           # Crawl depth of current_url

    # ── Raw & processed page content ──────────────────────────────────────────
    raw_pages:          Dict[str, str]       # url -> raw text from crawler
    _crawl_results:     Dict[str, Any]       # url -> full crawl4ai result objects
    cleaned_pages:      Dict[str, str]       # url -> cleaned/HTML-stripped text
    page_summaries:     Dict[str, Any]       # url -> structured summary dict

    # ── Fusion / report ───────────────────────────────────────────────────────
    merged_summary:     Dict[str, Any]       # Fused summary across all pages
    raw_fusion:         str                  # Raw LLM fusion output (pre-parse)
    final_report:       str                  # Rendered markdown report
    final_report_json:  Dict[str, Any]       # Structured JSON report

    # ── Validation & correction loop ──────────────────────────────────────────
    validation_report:  Dict[str, Any]       # Validator output
    correction_needed:  bool                 # Whether a correction pass is required
    correction_type:    str                  # "re_crawl" | "re_fuse"
    correction_attempts: int                 # Number of correction iterations so far
    max_corrections:    int                  # Max allowed correction iterations
    max_pages:          Optional[int]        # Max pages to crawl; None = unlimited

    # ── Vector store ──────────────────────────────────────────────────────────
    chroma_collection:  str                  # ChromaDB collection name used
    vector_store_ready: bool                 # True once vectorstore node succeeds

    # ── Chat / RAG ────────────────────────────────────────────────────────────
    messages:           List[Dict[str, str]] # Conversation history for RAG chat

    # ── Logging ───────────────────────────────────────────────────────────────
    status_log:         List[str]            # Human-readable progress messages
    error_log:          List[str]            # Non-fatal error messages