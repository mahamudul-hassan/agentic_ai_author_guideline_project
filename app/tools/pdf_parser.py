"""
PDF text extractor — async wrapper around pdfplumber / PyMuPDF.
"""
from __future__ import annotations
import asyncio
import logging
 
log = logging.getLogger(__name__)
 
 
def _extract_pdf_sync(url: str) -> str:
    """Synchronous PDF extraction (runs in thread pool)."""
    import io
    import requests
 
    try:
        resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        raw = resp.content
    except Exception as e:
        log.warning("PDF download failed for %s: %s", url, e)
        return ""
 
    # Try PyMuPDF first
    try:
        import fitz  # PyMuPDF
        doc  = fitz.open(stream=raw, filetype="pdf")
        text = "\n\n".join(page.get_text() for page in doc)
        if text.strip():
            return text
    except Exception:
        pass
 
    # Fallback: pdfplumber
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            return "\n\n".join(
                (p.extract_text() or "") for p in pdf.pages
            )
    except Exception as e:
        log.warning("pdfplumber also failed for %s: %s", url, e)
        return ""
 
 
async def extract_pdf_text_async(url: str) -> str:
    """Async PDF extraction — offloads blocking work to thread pool."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _extract_pdf_sync, url)
 
 
# Keep sync alias for any remaining sync callers
def extract_pdf_text(url: str) -> str:
    return _extract_pdf_sync(url)