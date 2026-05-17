"""
Link Filter Node — extracts links from the current page, uses the LLM
to decide if each linked URL is likely to contain author guideline
information, and adds qualifying ones to the crawl queue.
 
NO max_pages / max_depth hard limits.
The LLM relevance check is the only gate.
"""
from __future__ import annotations
import re
from urllib.parse import urlparse
 
from app.graph.state import AppState
from app.llm.router import call_llm
 
 
# ── Quick regex pre-filter (keeps cost low — only borderline links go to LLM) ──
 
_IRRELEVANT_RE = re.compile(
    r"(editorial.board|editor.in.chief|about.journal|contact.us|advertis"
    r"|subscribe|login|register|sign.in|career|job|news|blog|event"
    r"|conference|award|metrics|impact.factor|indexing|sitemap"
    r"|privacy.policy|cookie|terms.of.use|disclaimer"
    r"|shopping.cart|checkout|basket|store|buy.now"
    r"|social.media|twitter|linkedin|facebook|instagram|youtube)",
    re.IGNORECASE,
)
 
_RELEVANT_RE = re.compile(
    r"(author|submission|manuscript|guideline|instruction|format"
    r"|preparation|ethics|reference|figure|table|supplement|fee"
    r"|APC|copyright|open.access|peer.review|cover.letter"
    r"|word.limit|template|checklist|editorial.polic|guide"
    r"|for.authors|publish|review.process|data.availability"
    r"|conflict.of.interest|funding|acknowledgement|style.guide"
    r"|article.type|page.limit|abstract|keyword)",
    re.IGNORECASE,
)
 
# Publisher sibling domains
_PUBLISHER_SIBLINGS = {
    "sciencedirect.com":       ["elsevier.com", "journals.elsevier.com"],
    "elsevier.com":            ["sciencedirect.com", "journals.elsevier.com"],
    "journals.elsevier.com":   ["sciencedirect.com", "elsevier.com"],
    "link.springer.com":       ["springer.com", "nature.com", "biomedcentral.com"],
    "springer.com":            ["link.springer.com", "nature.com"],
    "nature.com":              ["link.springer.com", "springer.com"],
    "onlinelibrary.wiley.com": ["wiley.com", "wires.wiley.com"],
    "wiley.com":               ["onlinelibrary.wiley.com"],
    "tandfonline.com":         ["taylorandfrancis.com", "informa.com"],
    "taylorandfrancis.com":    ["tandfonline.com"],
    "emerald.com":             ["emeraldinsight.com", "emeraldpublishing.com"],
    "emeraldinsight.com":      ["emerald.com"],
    "ieeexplore.ieee.org":     ["ieee.org"],
    "ieee.org":                ["ieeexplore.ieee.org"],
    "academic.oup.com":        ["oxfordjournals.org", "oup.com"],
    "oxfordjournals.org":      ["academic.oup.com"],
    "journals.sagepub.com":    ["sagepub.com", "sage.com"],
    "sagepub.com":             ["journals.sagepub.com"],
    "cambridge.org":           ["journals.cambridge.org"],
    "journals.cambridge.org":  ["cambridge.org"],
    "mdpi.com":                ["res.mdpi.com"],
    "plos.org":                ["journals.plos.org"],
    "journals.plos.org":       ["plos.org"],
    "frontiersin.org":         ["loop.frontiersin.org"],
}
 
# LLM relevance prompt — used only for borderline links (regex didn't decide)
_LINK_RELEVANCE_PROMPT = """You are filtering links for an academic author guideline crawler.
 
Decide if the following URL and its anchor text are LIKELY to lead to a page
containing author guidelines, submission instructions, manuscript preparation
rules, editorial policies, publication fees, or peer review information.
 
URL: {url}
Anchor text: {anchor}
 
Answer with ONLY one word: YES or NO.
"""
 
 
def _allowed_domains(allowed_domain: str) -> set:
    base  = {allowed_domain, "www." + allowed_domain.lstrip("www.")}
    clean = allowed_domain.lstrip("www.")
    for key, siblings in _PUBLISHER_SIBLINGS.items():
        if key in clean or clean in key:
            for s in siblings:
                base.add(s)
                base.add("www." + s)
    return base
 
 
def _llm_is_relevant(url: str, anchor: str, model_config: dict) -> bool:
    """Ask the LLM whether the link is relevant. Returns True/False."""
    try:
        answer = call_llm(
            _LINK_RELEVANCE_PROMPT.format(url=url[:200], anchor=anchor[:100]),
            model_config,
        ).strip().upper()
        return answer.startswith("YES")
    except Exception:
        return False  # on LLM failure, don't follow
 
 
def link_filter_node(state: AppState) -> dict:
    """Filter links from the current page and add relevant ones to queue."""
    current_url    = state.get("current_url", "")
    current_depth  = state.get("current_depth", 0)
    allowed_domain = state.get("allowed_domain", "")
    keywords       = state.get("relevant_keywords", [])
    crawl_results  = state.get("_crawl_results", {})
    queue          = list(state.get("url_queue", []))
    visited        = state.get("visited_urls", [])
    failed         = state.get("failed_urls", [])
    model_config   = state.get("model_config", {})
    status_log     = list(state.get("status_log", []))
 
    if not current_url or current_url not in crawl_results:
        return {"url_queue": queue, "status_log": status_log}
 
    result      = crawl_results[current_url]
    links       = result.get("links", [])
 
    queued_urls = {item["url"] for item in queue}
    all_seen    = set(visited) | set(failed) | queued_urls
    allowed_set = _allowed_domains(allowed_domain)
 
    added = 0
    for link in links:
        url    = link.get("url", "")
        anchor = link.get("text", "")
 
        if not url or url in all_seen:
            continue
 
        netloc = urlparse(url).netloc.lower()
 
        # Domain check
        if allowed_domain and not any(a in netloc for a in allowed_set):
            continue
 
        combined = (url + " " + anchor).lower()
 
        # Hard reject: obviously irrelevant
        if _IRRELEVANT_RE.search(combined):
            continue
 
        # Hard accept: clearly relevant by regex
        if _RELEVANT_RE.search(combined):
            queue.append({"url": url, "depth": current_depth + 1})
            all_seen.add(url)
            added += 1
            continue
 
        # Keyword match: accept
        for kw in keywords:
            if kw.lower() in combined:
                queue.append({"url": url, "depth": current_depth + 1})
                all_seen.add(url)
                added += 1
                break
        else:
            # Borderline: ask LLM
            if _llm_is_relevant(url, anchor, model_config):
                queue.append({"url": url, "depth": current_depth + 1})
                all_seen.add(url)
                added += 1
 
    status_log.append(f"Added {added} links to queue (queue size: {len(queue)})")
    return {"url_queue": queue, "status_log": status_log}
 