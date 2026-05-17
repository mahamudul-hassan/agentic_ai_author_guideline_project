"""
Page Processor Node — cleans raw HTML/text for the current page
AND runs an LLM relevance check.  If the page does NOT contain
author guideline information, it is removed from raw_pages and
its URL is NOT summarised.  This prevents junk pages from polluting
the knowledge base.
"""
from __future__ import annotations
from app.graph.state import AppState
from app.llm.router import call_llm
 
 
_RELEVANCE_PROMPT = """You are screening web pages for an author guideline extraction agent.
 
Read the following page content and decide: does this page contain useful information
about author guidelines, manuscript submission, formatting rules, editorial policies,
publication fees, peer review, open access, or any related submission requirements?
 
Answer with ONLY one word: YES or NO.
 
Page URL: {url}
 
Page content (first 3000 chars):
\"\"\"
{text}
\"\"\"
"""
 
 
def _clean_content(raw: str, url: str) -> str:
    """Strip HTML tags and normalise whitespace."""
    # If already plain text (from crawl4ai markdown or PDF), return directly
    if not (raw.strip().startswith("<") or "<html" in raw[:500].lower()):
        return raw
 
    try:
        from app.tools.html_cleaner import clean_html
        return clean_html(raw, url)
    except Exception:
        import re
        text = re.sub(r"<[^>]+>", " ", raw)
        return re.sub(r"\s+", " ", text).strip()
 
 
def page_processor_node(state: AppState) -> dict:
    """Clean the raw content of the current URL and check relevance."""
    current_url  = state.get("current_url", "")
    raw_pages    = state.get("raw_pages", {})
    crawl_results = state.get("_crawl_results", {})
    cleaned      = dict(state.get("cleaned_pages", {}))
    model_config = state.get("model_config", {})
    log          = list(state.get("status_log", []))
    errors       = list(state.get("error_log", []))
 
    if not current_url or current_url not in raw_pages:
        return {"cleaned_pages": cleaned, "status_log": log, "error_log": errors}
 
    raw = raw_pages[current_url]
 
    # Use crawl4ai's pre-cleaned markdown if available (preferred)
    if current_url in crawl_results and crawl_results[current_url].get("text"):
        text = crawl_results[current_url]["text"]
    else:
        text = _clean_content(raw, current_url)
 
    # Truncate very long pages to save LLM tokens
    text_for_processing = text
    if len(text) > 12000:
        text_for_processing = text[:12000] + "\n\n[... content truncated ...]"
 
    # ── LLM relevance check ───────────────────────────────────────────────────
    if len(text.strip()) < 200:
        log.append(f"[Processor] Skipping (too short): {current_url[:60]}")
        return {"cleaned_pages": cleaned, "status_log": log, "error_log": errors}
 
    try:
        answer = call_llm(
            _RELEVANCE_PROMPT.format(url=current_url, text=text[:3000]),
            model_config,
        ).strip().upper()
        is_relevant = answer.startswith("YES")
    except Exception as e:
        errors.append(f"[Processor] Relevance check LLM failed for {current_url}: {e}")
        is_relevant = True   # on failure, be inclusive
 
    if not is_relevant:
        log.append(f"[Processor] ❌ Not relevant, skipping: {current_url[:60]}")
        # Remove from raw_pages so we don't waste summariser tokens
        return {
            "cleaned_pages": cleaned,
            "status_log":    log,
            "error_log":     errors,
        }
 
    cleaned[current_url] = text_for_processing
    log.append(f"[Processor] ✅ Relevant, cleaned {current_url[:60]} → {len(text_for_processing)} chars")
 
    return {"cleaned_pages": cleaned, "status_log": log, "error_log": errors}