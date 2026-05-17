"""
Async interface for the web crawler.

crawl_page_async wraps the robust synchronous crawl_page() from browser.py
in an asyncio thread executor so the rest of the async graph can await it.

browser.py tries backends in this order:
    curl_cffi → Playwright → requests → Scraping API / Jina (free fallback)

This handles academic publisher bot-protection (Elsevier, Springer, Wiley,
Taylor & Francis, Sage, Oxford, Cambridge, Emerald) that blocks plain httpx
or headless Chromium without browser fingerprinting.
"""
from __future__ import annotations

import asyncio
import logging

from app.tools.browser import crawl_page, is_pdf_url  # noqa: F401 — re-exported

log = logging.getLogger(__name__)


async def crawl_page_async(url: str, use_playwright: bool = True) -> dict:
    """
    Async wrapper around the synchronous crawl_page().

    Runs crawl_page in a thread pool so it doesn't block the event loop.
    Returns the same dict shape:
        url, html, text, links, title, error
    """
    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(
            None,                          # default ThreadPoolExecutor
            lambda: crawl_page(url, use_playwright=use_playwright),
        )
        return result
    except Exception as e:
        log.error("crawl_page_async failed for %s: %s", url[:80], e)
        return {
            "url":   url,
            "html":  "",
            "text":  "",
            "links": [],
            "title": "",
            "error": str(e),
        }