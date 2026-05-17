"""
HTML cleaning utilities — uses trafilatura for main content extraction,
falls back to BeautifulSoup if trafilatura yields nothing.
 
IMPORTANT: extract_links() must be called on RAW HTML, not cleaned text,
because the cleaning step removes nav/sidebar which contains most of the
author-guideline section links on publisher sites.
"""
from __future__ import annotations
import re
from urllib.parse import urljoin, urlparse
 
 
def clean_html(html: str, url: str = "") -> str:
    """Extract clean readable text from raw HTML."""
 
    # ── 1. trafilatura (best quality) ─────────────────────────────────────────
    try:
        import trafilatura
        text = trafilatura.extract(
            html,
            include_tables=True,
            include_links=False,
            no_fallback=False,
            favor_precision=False,
            include_comments=False,
        )
        if text and len(text.strip()) > 200:
            return _post_clean(text)
    except Exception:
        pass
 
    # ── 2. BeautifulSoup — targeted content selectors ─────────────────────────
    try:
        from bs4 import BeautifulSoup
 
        # Try html5lib first (handles malformed / React-injected HTML better)
        try:
            soup = BeautifulSoup(html, "html5lib")
        except Exception:
            soup = BeautifulSoup(html, "lxml")
 
        # Try to isolate main content area before stripping tags
        content = (
            soup.find("main")
            or soup.find("article")
            or soup.find(id=re.compile(r"content|body|main|article", re.I))
            or soup.find(class_=re.compile(
                r"content|body|article|guideline|author|submission|instruction",
                re.I,
            ))
            or soup
        )
 
        # Remove pure noise (keep nav for link extraction — we work on a COPY here)
        for tag in content.find_all(
            ["script", "style", "noscript", "iframe", "svg",
             "img", "video", "audio", "canvas", "figure"]
        ):
            tag.decompose()
 
        text = content.get_text(separator="\n")
        cleaned = _post_clean(text)
        if len(cleaned) > 200:
            return cleaned
    except Exception:
        pass
 
    # ── 3. Last resort: strip all tags ────────────────────────────────────────
    text = re.sub(r"<[^>]+>", " ", html)
    return _post_clean(text)
 
 
def _post_clean(text: str) -> str:
    """Normalise whitespace and remove empty lines."""
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line and len(line) > 3]
    result = []
    blank_count = 0
    for line in lines:
        if line == "":
            blank_count += 1
            if blank_count <= 2:
                result.append(line)
        else:
            blank_count = 0
            result.append(line)
    return "\n".join(result)
 
 
def extract_links(html: str, base_url: str) -> list[dict]:
    """
    Return list of {url, text} dicts from <a> tags in raw HTML.
 
    MUST be called on raw HTML, NOT on cleaned text.
    Also captures data-href attributes used by some React-rendered
    publisher navigation components.
    """
    try:
        from bs4 import BeautifulSoup
 
        try:
            soup = BeautifulSoup(html, "html5lib")
        except Exception:
            soup = BeautifulSoup(html, "lxml")
 
        links = []
        seen  = set()
 
        def _add(href: str, text: str) -> None:
            href = href.strip()
            if not href:
                return
            if href.startswith(("#", "mailto:", "tel:", "javascript:", "void")):
                return
            full   = urljoin(base_url, href)
            parsed = urlparse(full)
            clean  = parsed._replace(fragment="").geturl()
            if clean not in seen and clean.startswith("http"):
                seen.add(clean)
                links.append({"url": clean, "text": text[:200]})
 
        # Standard <a href>
        for a in soup.find_all("a", href=True):
            _add(a["href"], a.get_text(strip=True))
 
        # React router links that use data-href
        for el in soup.find_all(attrs={"data-href": True}):
            _add(el["data-href"], el.get_text(strip=True))
 
        # <link rel="alternate"> and <area href> (sometimes used in sitemaps)
        for el in soup.find_all(["area"], href=True):
            _add(el["href"], el.get("alt", ""))
 
        return links
    except Exception:
        return []
 
 
def chunk_text(text: str, max_chars: int = 8000) -> list[str]:
    """Split text into chunks of max_chars, respecting paragraph boundaries."""
    if len(text) <= max_chars:
        return [text]
 
    paragraphs = text.split("\n\n")
    chunks = []
    current = []
    current_len = 0
 
    for para in paragraphs:
        if current_len + len(para) > max_chars and current:
            chunks.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += len(para)
 
    if current:
        chunks.append("\n\n".join(current))
 
    return chunks