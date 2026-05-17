"""
Crawler Node — pops the next URL from the queue and fetches it
using the async crawl4ai browser.  The LangGraph node itself is
synchronous (LangGraph requirement) but spawns an asyncio event
loop internally to run the async crawl.
"""
from __future__ import annotations
import asyncio
import logging
 
from app.graph.state import AppState
from app.tools.async_browser import crawl_page_async, is_pdf_url
 
log = logging.getLogger(__name__)
 
 
def _run_async(coro):
    """Run an async coroutine from a sync context safely."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # We are inside Streamlit / another running loop — use a new thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result(timeout=120)
        else:
            return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)
 
 
def crawler_node(state: AppState) -> dict:
    """Fetch the next URL in the queue."""
    queue   = list(state.get("url_queue", []))
    visited = list(state.get("visited_urls", []))
    failed  = list(state.get("failed_urls", []))
    raw     = dict(state.get("raw_pages", {}))
    crawl_results = dict(state.get("_crawl_results", {}))  # stores full result objects
    status_log  = list(state.get("status_log", []))
    errors  = list(state.get("error_log", []))
 
    # Pop the first unvisited URL
    current_item = None
    while queue:
        item = queue.pop(0)
        url  = item["url"]
        if url not in visited and url not in failed:
            current_item = item
            break
 
    if not current_item:
        status_log.append("Queue exhausted — no more URLs to visit.")
        return {
            "url_queue":     queue,
            "visited_urls":  visited,
            "failed_urls":   failed,
            "raw_pages":     raw,
            "_crawl_results": crawl_results,
            "current_url":   "",
            "current_depth": 0,
            "status_log":    status_log,
            "error_log":     errors,
        }
 
    url   = current_item["url"]
    depth = current_item.get("depth", 0)
    short = url[:70]
 
    status_log.append(f"Crawling (depth {depth}): {short}")
 
    # ── Async crawl ───────────────────────────────────────────────────────────
    result = _run_async(crawl_page_async(url))
 
    if result.get("text") and len(result["text"].strip()) > 150:
        raw[url] = result["html"] or result["text"]
        crawl_results[url] = result            # keep full result for link extraction
        visited.append(url)
        title = result.get("title", "") or short
        status_log.append(
            f"✅ Crawled: {title[:55]} — {len(result['text']):,} chars, "
            f"{len(result.get('links', []))} links found"
        )
    else:
        failed.append(url)
        err = result.get("error", "Empty content returned")
        errors.append(f"❌ Failed: {short} — {err[:120]}")
        status_log.append(f"❌ Could not load: {short}")
 
    return {
        "url_queue":      queue,
        "visited_urls":   visited,
        "failed_urls":    failed,
        "raw_pages":      raw,
        "_crawl_results": crawl_results,
        "current_url":    url,
        "current_depth":  depth,
        "status_log":     status_log,
        "error_log":      errors,
    }