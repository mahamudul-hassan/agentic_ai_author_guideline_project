"""
Queue Manager Node — decides whether to continue crawling or move to fusion.
Respects an optional max_pages limit set by the user (None = crawl all).
"""
from __future__ import annotations
from app.graph.state import AppState


def queue_manager_node(state: AppState) -> dict:
    """Log queue status (routing is done by the conditional edge function)."""
    queue     = state.get("url_queue", [])
    visited   = state.get("visited_urls", [])
    max_pages = state.get("max_pages")          # None means unlimited
    log       = list(state.get("status_log", []))

    remaining = len(queue)
    total     = len(visited)

    limit_str = f" / {max_pages}" if max_pages is not None else ""
    log.append(
        f"[QueueManager] Pages visited: {total}{limit_str} | "
        f"Remaining in queue: {remaining}"
    )
    return {"status_log": log}


# ── Conditional edge function ──────────────────────────────────────────────

def should_continue_crawling(state: AppState) -> str:
    """Return 'crawl' if queue has URLs and page limit not reached, else 'fuse'."""
    queue     = state.get("url_queue", [])
    visited   = state.get("visited_urls", [])
    max_pages = state.get("max_pages")          # None = no limit

    if not queue:
        return "fuse"

    if max_pages is not None and len(visited) >= max_pages:
        return "fuse"

    return "crawl"