"""
Planner Node — analyses the start URL and creates a crawl strategy.
No max_depth / max_pages — the LLM relevance filter decides per link.
"""
from __future__ import annotations
import json
import re
from urllib.parse import urlparse
 
from app.graph.state import AppState
from app.llm.router import call_llm
 
 
_PLANNER_PROMPT = """You are a research planner for academic journal author guidelines.
 
Given the URL below, create a focused crawl plan.
 
URL: {url}
 
Return a JSON object with EXACTLY these fields (no extra text, no markdown fences):
{{
  "journal_name": "<inferred journal/publisher name>",
  "relevant_keywords": ["submission", "manuscript", "formatting", "ethics", "references",
                         "word limit", "figure", "table", "copyright", "APC", "fee",
                         "supplementary", "cover letter", "peer review", "open access",
                         "template", "checklist", "author", "guideline", "instruction",
                         "preparation", "editorial", "review process", "publication"],
  "priority_sections": ["author guidelines", "instructions for authors",
                         "submission guidelines", "manuscript preparation",
                         "guide for authors", "preparing your manuscript",
                         "editorial policies", "publication ethics"]
}}
 
Adjust relevant_keywords and priority_sections based on the URL context.
Return ONLY the JSON object.
"""
 
 
def planner_node(state: AppState) -> dict:
    """Initialize crawl plan from the start URL."""
    url          = state.get("start_url", "")
    model_config = state.get("model_config", {})
    log          = list(state.get("status_log", []))
    errors       = list(state.get("error_log", []))
 
    log.append(f"[Planner] Analysing URL: {url}")
 
    parsed         = urlparse(url)
    allowed_domain = parsed.netloc
 
    try:
        raw  = call_llm(_PLANNER_PROMPT.format(url=url), model_config)
        raw  = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        plan = json.loads(raw)
    except Exception as e:
        errors.append(f"[Planner] LLM failed: {e}. Using defaults.")
        plan = {
            "journal_name": allowed_domain,
            "relevant_keywords": [
                "submission", "manuscript", "format", "guideline",
                "author", "ethics", "reference", "figure", "APC",
                "word limit", "copyright", "open access", "template",
                "checklist", "instruction", "preparation", "peer review",
                "publication", "editorial", "cover letter",
            ],
            "priority_sections": [
                "author guidelines", "instructions for authors",
                "guide for authors", "submission guidelines",
                "editorial policies", "publication ethics",
            ],
        }
 
    log.append(f"[Planner] Journal: {plan.get('journal_name', 'Unknown')}")
    log.append("[Planner] No page/depth limit — LLM decides relevance per link.")
 
    return {
        "allowed_domain":    allowed_domain,
        "relevant_keywords": plan.get("relevant_keywords", []),
        "url_queue":         [{"url": url, "depth": 0}],
        "visited_urls":      [],
        "failed_urls":       [],
        "raw_pages":         {},
        "cleaned_pages":     {},
        "page_summaries":    {},
        "correction_attempts": 0,
        "max_corrections":   2,
        "correction_needed": False,
        "vector_store_ready": False,
        "status_log":        log,
        "error_log":         errors,
    }