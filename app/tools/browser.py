"""
Self‑contained web crawler.
Tries in order: curl_cffi → Playwright → requests → Scraping API (if configured) → Jina (free fallback).
"""
from __future__ import annotations

import os
import re
import time
import random
import logging
import urllib3
from urllib.parse import urljoin, urlparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Optional, fallback if no lxml
try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

log = logging.getLogger(__name__)

# ── User-agent pool ───────────────────────────────────────────────────────────

_USER_AGENTS = [
    (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/123.0.0.0 Safari/537.36"
    ),
    (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.6261.112 Safari/537.36 Edg/122.0.2365.80"
    ),
]

_CURL_IMPERSONATE = ["chrome124", "chrome124", "edge99"]


def _ua() -> str:
    return random.choice(_USER_AGENTS)


# ── Publisher host detection ──────────────────────────────────────────────────

def _host(url: str) -> str:
    return urlparse(url).netloc.lower().lstrip("www.")


_ELSEVIER_HOSTS  = {"sciencedirect.com", "elsevier.com", "journals.elsevier.com"}
_SPRINGER_HOSTS  = {"springer.com", "link.springer.com", "springerlink.com", "nature.com"}
_WILEY_HOSTS     = {"wiley.com", "onlinelibrary.wiley.com"}
_TANDF_HOSTS     = {"tandfonline.com", "taylorandfrancis.com"}
_EMERALD_HOSTS   = {"emerald.com", "emeraldinsight.com"}
_OXFORD_HOSTS    = {"academic.oup.com", "oxfordjournals.org"}
_SAGE_HOSTS      = {"journals.sagepub.com", "sagepub.com"}
_CAMBRIDGE_HOSTS = {"cambridge.org", "journals.cambridge.org"}


def _match(host: str, host_set: set) -> bool:
    return any(h in host for h in host_set)


# ── Common browser headers ────────────────────────────────────────────────────

def _browser_headers(ua: str | None = None) -> dict:
    return {
        "User-Agent":                ua or _ua(),
        "Accept":                    "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language":           "en-US,en;q=0.9",
        "Accept-Encoding":           "gzip, deflate, br",
        "Connection":                "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest":            "document",
        "Sec-Fetch-Mode":            "navigate",
        "Sec-Fetch-Site":            "none",
        "Sec-Fetch-User":            "?1",
        "DNT":                       "1",
        "Cache-Control":             "max-age=0",
    }


# ── Publisher consent cookies ─────────────────────────────────────────────────

def _publisher_cookies(host: str) -> dict:
    c: dict[str, str] = {}
    if _match(host, _ELSEVIER_HOSTS):
        c.update({"GDPR_CONSENT": "true", "cookiesAccepted": "true", "gdpr_consent": "1"})
    if _match(host, _WILEY_HOSTS):
        c.update({"OptanonAlertBoxClosed": "2024-01-01T00:00:00.000Z",
                  "OptanonConsent": "isIABGlobal=false&datestamp=Wed+Jan+01+2024"})
    if _match(host, _TANDF_HOSTS):
        c.update({"cookieConsent": "true", "hasConsented": "true"})
    if _match(host, _SPRINGER_HOSTS):
        c.update({"cookieConsent": "accepted", "cookiesAccepted": "true"})
    if _match(host, _EMERALD_HOSTS):
        c.update({"cookieconsent_status": "dismiss"})
    if _match(host, _OXFORD_HOSTS):
        c.update({"cookieconsent_status": "allow"})
    if _match(host, _SAGE_HOSTS):
        c.update({"CookieConsent": "{stamp:'true',necessary:true,preferences:true,statistics:true,marketing:true}"})
    if _match(host, _CAMBRIDGE_HOSTS):
        c.update({"cc_analytics": "1", "cc_necessary": "1"})
    return c


# ── JS shell / empty page detection ──────────────────────────────────────────

def _looks_empty(html: str) -> bool:
    if not html or len(html) < 500:
        return True
    lower = html.lower()
    body_pos = lower.find("<body")
    if body_pos != -1 and len(html) - body_pos < 600:
        return True
    for marker in ("cf-browser-verification", "cf_chl_prog", "just a moment",
                   "enable javascript", "checking your browser", "__cf_chl_"):
        if marker in lower:
            return True
    return False


def _is_good_result(result: dict) -> bool:
    text = result.get("text", "")
    if not text or len(text.strip()) < 150:
        return False
    html = result.get("html", "")
    if html and _looks_empty(html):
        return False
    return True


# ── HTML cleaning and link extraction (self‑contained) ────────────────────────

def clean_html(html: str, url: str = "") -> str:
    """Extract readable text from HTML."""
    if not html or not BeautifulSoup:
        return ""
    soup = BeautifulSoup(html, "lxml")
    # Remove invisible elements
    for tag in soup.find_all(["script", "style", "nav", "footer", "header", "noscript", "meta", "link"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    # Collapse multiple newlines
    text = re.sub(r"\n\s*\n", "\n", text)
    return text


def extract_links(html: str, base_url: str = "") -> list[dict]:
    """Extract all <a href> links and return [{url, text}]."""
    if not html or not BeautifulSoup:
        return []
    soup = BeautifulSoup(html, "lxml")
    links = []
    seen = set()
    for a in soup.find_all("a", href=True):
        href = a.get("href").strip()
        if not href or href.startswith(("javascript:", "#", "mailto:")):
            continue
        full = urljoin(base_url, href)
        if full not in seen:
            seen.add(full)
            links.append({"url": full, "text": a.get_text(strip=True)[:200]})
    return links


# ── Main public API ───────────────────────────────────────────────────────────

def crawl_page(url: str, use_playwright: bool = True, retries: int = 2) -> dict:
    empty      = {"url": url, "html": "", "text": "", "links": [], "title": "", "error": ""}
    last_error = ""

    for attempt in range(retries + 1):
        if attempt > 0:
            wait = 2 ** attempt + random.uniform(0, 1)
            log.info("Retry %d/%d for %s (wait=%.1fs)", attempt, retries, url[:70], wait)
            time.sleep(wait)

        # 1. curl_cffi
        try:
            result = _crawl_curl_cffi(url)
            if _is_good_result(result):
                log.info("[curl_cffi] OK %s", url[:70])
                return result
            last_error = result.get("error") or "curl_cffi insufficient"
        except Exception as e:
            last_error = f"curl_cffi error: {e}"

        # 2. Playwright
        if use_playwright:
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(_crawl_playwright, url)
                    result = future.result(timeout=90)
                if _is_good_result(result):
                    log.info("[playwright] OK %s", url[:70])
                    return result
                last_error = result.get("error") or "Playwright insufficient"
            except FuturesTimeout:
                last_error = "Playwright timed out (90s)"
            except Exception as e:
                last_error = f"Playwright error: {e}"

        # 3. requests
        try:
            result = _crawl_requests(url)
            if _is_good_result(result):
                log.info("[requests] OK %s", url[:70])
                return result
            last_error = result.get("error") or "requests insufficient"
        except Exception as e:
            last_error = f"requests error: {e}"

    # All direct methods failed → API fallback
    log.info("Direct methods failed, trying API fallback for %s", url[:70])
    scraping_api_url = os.getenv("SCRAPING_API_URL", "").strip()
    scraping_api_key = os.getenv("SCRAPING_API_KEY", "").strip()
    if scraping_api_url:
        try:
            result = _crawl_via_scraping_api(url, scraping_api_url, scraping_api_key)
            if _is_good_result(result):
                log.info("[scraping_api] OK %s", url[:70])
                return result
            last_error = result.get("error") or "Scraping API insufficient"
        except Exception as e:
            last_error = f"Scraping API error: {e}"
    else:
        try:
            result = _crawl_jina(url)
            if _is_good_result(result):
                log.info("[jina] OK %s (API fallback)", url[:70])
                return result
            last_error = result.get("error") or "Jina insufficient"
        except Exception as e:
            last_error = f"Jina error: {e}"

    return {**empty, "error": last_error}


# ── 1. curl_cffi ──────────────────────────────────────────────────────────────

def _crawl_curl_cffi(url: str) -> dict:
    try:
        from curl_cffi import requests as curl_req
    except ImportError:
        raise RuntimeError("curl_cffi not installed: pip install curl_cffi")

    host   = _host(url)
    parsed = urlparse(url)
    empty  = {"url": url, "html": "", "text": "", "links": [], "title": "", "error": ""}

    ses = curl_req.Session(impersonate=random.choice(_CURL_IMPERSONATE))
    ses.headers.update(_browser_headers())
    ses.cookies.update(_publisher_cookies(host))

    try:
        ses.get(f"{parsed.scheme}://{parsed.netloc}/", timeout=15, allow_redirects=True)
        time.sleep(0.4)
    except Exception:
        pass

    try:
        resp = ses.get(url, timeout=45, allow_redirects=True)
    except Exception as e:
        return {**empty, "error": f"curl_cffi GET failed: {e}"}

    if resp.status_code >= 400:
        return {**empty, "error": f"HTTP {resp.status_code}"}

    html  = resp.text
    text  = clean_html(html, url)
    links = extract_links(html, url)
    title = _extract_title(html)
    return {"url": url, "html": html, "text": text, "links": links, "title": title, "error": ""}


# ── 2. Playwright ─────────────────────────────────────────────────────────────

_STEALTH_JS = """
Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
Object.defineProperty(navigator, 'plugins', {
    get: () => {
        const arr = [
            {name:'Chrome PDF Plugin',  filename:'internal-pdf-viewer'},
            {name:'Chrome PDF Viewer',  filename:'mhjfbmdgcfjbbpaeojofohoefgiehjai'},
            {name:'Native Client',      filename:'internal-nacl-plugin'},
        ];
        arr.item = i => arr[i];
        arr.namedItem = n => arr.find(p => p.name === n) || null;
        arr.refresh = () => {};
        return arr;
    }
});
Object.defineProperty(navigator, 'languages', {get: () => ['en-US', 'en']});
window.chrome = {runtime: {}};
const _op = window.navigator.permissions.query;
window.navigator.permissions.query = p =>
    p.name === 'notifications' ? Promise.resolve({state: Notification.permission}) : _op(p);
const _gp = WebGLRenderingContext.prototype.getParameter;
WebGLRenderingContext.prototype.getParameter = function(p) {
    if (p === 37445) return 'Intel Inc.';
    if (p === 37446) return 'Intel Iris OpenGL Engine';
    return _gp.call(this, p);
};
"""


def _crawl_playwright(url: str) -> dict:
    from playwright.sync_api import sync_playwright, TimeoutError as PwTimeout

    host   = _host(url)
    parsed = urlparse(url)
    domain = parsed.netloc
    empty  = {"url": url, "html": "", "text": "", "links": [], "title": "", "error": ""}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=[
                "--no-sandbox", "--disable-setuid-sandbox",
                "--disable-dev-shm-usage", "--disable-gpu",
                "--disable-blink-features=AutomationControlled",
                "--disable-web-security", "--window-size=1280,900",
                "--disable-extensions", "--no-first-run", "--mute-audio",
            ],
        )
        context = browser.new_context(
            user_agent=_ua(),
            ignore_https_errors=True,
            java_script_enabled=True,
            viewport={"width": 1280, "height": 900},
            locale="en-US",
            timezone_id="America/New_York",
            extra_http_headers=_browser_headers(),
        )

        pw_cookies = [
            {"name": k, "value": v, "domain": domain, "path": "/",
             "httpOnly": False, "secure": True}
            for k, v in _publisher_cookies(host).items()
        ]
        if pw_cookies:
            try:
                context.add_cookies(pw_cookies)
            except Exception:
                pass

        page = context.new_page()
        page.add_init_script(_STEALTH_JS)
        try:
            from playwright_stealth import stealth_sync
            stealth_sync(page)
        except ImportError:
            pass

        try:
            page.goto(url, wait_until="domcontentloaded", timeout=45_000)
        except PwTimeout:
            pass

        _pw_wait(page, host)
        _pw_dismiss_consent(page)
        _pw_scroll(page)
        _pw_expand(page)
        time.sleep(1.2)

        try:
            html  = page.content()
            title = page.title()
        except Exception as e:
            return {**empty, "error": f"Playwright page.content() failed: {e}"}
        finally:
            try:
                browser.close()
            except Exception:
                pass

    text  = clean_html(html, url)
    links = extract_links(html, url)
    return {"url": url, "html": html, "text": text, "links": links, "title": title, "error": ""}


def _pw_wait(page, host: str) -> None:
    if _match(host, _ELSEVIER_HOSTS):
        selectors = [".author-info", ".article-body", "#body", "main", "article",
                     "[class*='GuideForAuthors']", "[data-aa-region='article-body']"]
    elif _match(host, _SPRINGER_HOSTS):
        selectors = [".c-article-body", "main", "article", ".page-body"]
    elif _match(host, _WILEY_HOSTS):
        selectors = [".article__body", "main", "article", ".publication-content"]
    elif _match(host, _TANDF_HOSTS):
        selectors = [".NLM_sec", "main", "article", ".articleBody"]
    elif _match(host, _OXFORD_HOSTS):
        selectors = ["main", "article", ".widget-ArticleFulltext"]
    elif _match(host, _SAGE_HOSTS):
        selectors = ["main", "article", ".article__body"]
    elif _match(host, _CAMBRIDGE_HOSTS):
        selectors = ["main", "article", ".article-body"]
    else:
        selectors = ["main", "article", ".content", "#content"]

    for sel in selectors:
        try:
            page.wait_for_selector(sel, timeout=8_000, state="attached")
            return
        except Exception:
            continue
    try:
        page.wait_for_load_state("networkidle", timeout=15_000)
    except Exception:
        pass


def _pw_dismiss_consent(page) -> None:
    for sel in [
        "#onetrust-accept-btn-handler", "#accept-recommended-btn-handler",
        "#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAll",
        "button[id*='accept']", "button[class*='accept']",
        "button:has-text('Accept All')", "button:has-text('Accept all')",
        "button:has-text('Accept Cookies')", "button:has-text('I Accept')",
        "button:has-text('I agree')", "button:has-text('Got it')",
        "button:has-text('Agree')", "button:has-text('Allow all')",
    ]:
        try:
            el = page.query_selector(sel)
            if el and el.is_visible():
                el.click(timeout=2_000)
                time.sleep(0.8)
                return
        except Exception:
            continue


def _pw_scroll(page) -> None:
    try:
        page.evaluate("""
            async () => {
                await new Promise(resolve => {
                    const total = document.body.scrollHeight || 5000;
                    const step  = Math.ceil(total / 10);
                    let pos = 0;
                    const t = setInterval(() => {
                        window.scrollBy(0, step);
                        pos += step;
                        if (pos >= total) { clearInterval(t); setTimeout(resolve, 400); }
                    }, 200);
                });
            }
        """)
        time.sleep(0.8)
        page.evaluate("window.scrollTo(0, 0)")
    except Exception:
        pass


def _pw_expand(page) -> None:
    for sel in ["[aria-expanded='false']", "details:not([open]) summary",
                ".show-more", "button[class*='expand']", "[class*='ShowMore']"]:
        try:
            for el in page.query_selector_all(sel)[:10]:
                try:
                    if el.is_visible():
                        el.click(timeout=1_500)
                        time.sleep(0.25)
                except Exception:
                    pass
        except Exception:
            pass


# ── 3. requests ───────────────────────────────────────────────────────────────

def _crawl_requests(url: str) -> dict:
    import requests as req

    host   = _host(url)
    parsed = urlparse(url)
    empty  = {"url": url, "html": "", "text": "", "links": [], "title": "", "error": ""}

    session = req.Session()
    session.headers.update(_browser_headers())
    session.cookies.update(_publisher_cookies(host))

    try:
        session.get(f"{parsed.scheme}://{parsed.netloc}/", timeout=15, allow_redirects=True)
        time.sleep(0.5)
    except Exception:
        pass

    try:
        resp = session.get(url, timeout=45, allow_redirects=True)
    except req.exceptions.SSLError:
        try:
            resp = session.get(url, timeout=45, allow_redirects=True, verify=False)
        except Exception as e:
            return {**empty, "error": f"SSL retry failed: {e}"}
    except Exception as e:
        return {**empty, "error": f"Connection failed: {e}"}

    if resp.status_code >= 400:
        return {**empty, "error": f"HTTP {resp.status_code}"}

    html  = resp.text
    text  = clean_html(html, url)
    links = extract_links(html, url)
    title = _extract_title(html)
    return {"url": url, "html": html, "text": text, "links": links, "title": title, "error": ""}


# ── 4. External Scraping API (generic) ────────────────────────────────────────

def _crawl_via_scraping_api(url: str, api_url: str, api_key: str = "") -> dict:
    import requests as req
    empty = {"url": url, "html": "", "text": "", "links": [], "title": "", "error": ""}

    params = {"url": url}
    if api_key:
        params["api_key"] = api_key
    try:
        resp = req.get(api_url, params=params, timeout=60)
        resp.raise_for_status()
        html = resp.text
        text = clean_html(html, url)
        links = extract_links(html, url)
        title = _extract_title(html)
        return {"url": url, "html": html, "text": text, "links": links, "title": title, "error": ""}
    except Exception as e:
        return {**empty, "error": f"Scraping API failed: {e}"}


# ── 5. Jina AI Reader (free fallback) ─────────────────────────────────────────

def _crawl_jina(url: str) -> dict:
    import requests as req
    empty    = {"url": url, "html": "", "text": "", "links": [], "title": "", "error": ""}
    jina_url = f"https://r.jina.ai/{url}"

    headers = {
        "Accept":              "application/json",
        "X-Return-Format":     "markdown",
        "X-Timeout":           "30",
        "X-With-Links-Summary":"true",
    }

    jina_key = os.getenv("JINA_API_KEY", "").strip()
    if jina_key:
        headers["Authorization"] = f"Bearer {jina_key}"

    try:
        resp = req.get(jina_url, headers=headers, timeout=45)
    except Exception as e:
        return {**empty, "error": f"Jina connection failed: {e}"}

    if resp.status_code == 429:
        return {**empty, "error": "Jina rate limit hit — add JINA_API_KEY to .env (free at jina.ai)"}
    if resp.status_code >= 400:
        return {**empty, "error": f"Jina HTTP {resp.status_code}"}

    try:
        data  = resp.json()
        text  = data.get("data", {}).get("content", "") or ""
        title = data.get("data", {}).get("title", "")    or ""
        links = _parse_jina_links(text, url)
        return {
            "url":   url,
            "html":  text,
            "text":  text,
            "links": links,
            "title": title,
            "error": "",
        }
    except Exception:
        text  = resp.text or ""
        links = _parse_jina_links(text, url)
        return {
            "url":   url,
            "html":  text,
            "text":  text,
            "links": links,
            "title": "",
            "error": "",
        }


def _parse_jina_links(markdown: str, base_url: str) -> list[dict]:
    links = []
    seen  = set()
    for m in re.finditer(r'\[([^\]]*)\]\((https?://[^)]+)\)', markdown):
        text = m.group(1).strip()
        href = m.group(2).strip()
        full = urljoin(base_url, href)
        if full not in seen:
            seen.add(full)
            links.append({"url": full, "text": text[:200]})
    return links


# ── Shared helpers ────────────────────────────────────────────────────────────

def _extract_title(html: str) -> str:
    if not html or not BeautifulSoup:
        return ""
    try:
        t = BeautifulSoup(html, "lxml").find("title")
        return t.get_text(strip=True) if t else ""
    except Exception:
        return ""


def is_pdf_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.path.lower().endswith(".pdf") or "pdf" in parsed.query.lower()