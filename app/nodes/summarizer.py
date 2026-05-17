"""
Summarizer Node — extracts ALL author-guideline information from a page,
not just the 12 fixed fields. Uses a two-pass approach:
  Pass 1: extract the standard core fields.
  Pass 2: extract any additional guideline topics not covered by core fields.
Both passes are merged into one summary dict per page.
"""
from __future__ import annotations
import json
import re

from app.graph.state import AppState
from app.llm.router import call_llm


_SUMMARIZER_SYSTEM = (
    "You are a specialist in academic publishing. "
    "Extract author guideline information from journal web pages with maximum "
    "completeness and accuracy. Never omit or abbreviate important details."
)

_CORE_PROMPT = """Analyse the following page from a journal's author guideline section.

Page URL: {url}

Page content:
\"\"\"
{text}
\"\"\"

Extract EVERY piece of information relevant to authors. Return a JSON object.
For each field, write FULL details — do not summarise or truncate.
Use empty string "" or empty list [] only if the information is genuinely absent.

{{
  "page_title": "<exact page title>",
  "page_summary": "<comprehensive paragraph describing everything covered on this page>",
  "manuscript_types": ["<full description of each article type accepted, including scope and purpose>"],
  "word_limits": {{"<article type>": "<exact word/page count with any conditions>"}},
  "submission_format": "<exact file formats required, e.g. Word .docx, LaTeX, PDF — include version requirements>",
  "formatting_rules": ["<complete rule including all specifications — font, size, spacing, margins, line numbers, etc.>"],
  "language_requirements": "<language, dialect, spell-check standard (e.g. British English), editing requirements>",
  "reference_style": "<exact style name and version, e.g. APA 7th edition, Vancouver, numbered>",
  "reference_rules": ["<complete rule — formatting, limits, DOI requirements, URL policy, etc.>"],
  "figure_requirements": ["<full spec — DPI, colour mode, file format, size, labelling, caption rules>"],
  "table_requirements": ["<full spec — format, footnotes, sizing, caption placement>"],
  "ethics_requirements": ["<full policy — IRB/ethics approval, informed consent, animal ethics, data integrity, plagiarism, AI use policy>"],
  "authorship_criteria": ["<who qualifies as author, contributor roles, ORCID requirements, order of authors>"],
  "conflict_of_interest": "<full disclosure policy and requirements>",
  "data_availability": "<data sharing policy, repository requirements, data statement requirements>",
  "apc_fees": "<exact fee amounts, currency, what is covered, waiver policy, institutional agreements>",
  "open_access_policy": "<full OA options, licences (CC BY etc.), embargo periods, self-archiving policy>",
  "copyright_transfer": "<copyright policy, licence type author retains, transfer agreement details>",
  "cover_letter": "<exactly what the cover letter must contain, any specific statements required>",
  "supplementary_materials": ["<full rules — what is allowed, size limits, formats, review policy>"],
  "submission_process": ["<step-by-step instructions for submitting, portal name, registration, file order>"],
  "revision_process": "<how revisions are handled, timeline, response letter requirements>",
  "peer_review_type": "<single-blind / double-blind / open / post-publication — full description>",
  "editorial_policies": ["<editorial standards, editorial board policies, preprint policy>"],
  "important_notes": ["<any critical warnings, common mistakes, special requirements that authors must not miss>"]
}}

Return ONLY the JSON object. No markdown fences. No extra text.
"""

_ADDITIONAL_PROMPT = """You already extracted the standard fields from this journal page.
Now identify ANY OTHER author-guideline information present that was NOT captured in the standard fields.

Page URL: {url}

Page content:
\"\"\"
{text}
\"\"\"

Standard fields already extracted: {existing_keys}

Look for topics such as: appeals process, expression of concern, post-publication corrections,
special issue policies, conference paper policy, simultaneous submission, prior publication,
language editing services, templates provided, style guides, nomenclature rules, abbreviation policy,
clinical trial registration, systematic review registration, statistical reporting standards,
software/code sharing, units of measurement, proofs process, offprints, indexing information,
impact factor, journal scope, submission fees, fast-track options, invited reviews policy,
or any other topic relevant to authors.

Return a JSON object where each key is a SHORT snake_case topic name and each value is a
DETAILED string or list describing that topic fully.
Return {{}} if there is truly nothing additional.
Return ONLY the JSON. No markdown fences.
"""


def summarizer_node(state: AppState) -> dict:
    """Generate a comprehensive structured summary for the current page."""
    current_url  = state.get("current_url", "")
    cleaned      = state.get("cleaned_pages", {})
    summaries    = dict(state.get("page_summaries", {}))
    model_config = state.get("model_config", {})
    log          = list(state.get("status_log", []))
    errors       = list(state.get("error_log", []))

    text = cleaned.get(current_url, "")
    if not text or not current_url:
        return {"page_summaries": summaries, "status_log": log, "error_log": errors}

    if len(text.strip()) < 200:
        log.append(f"[Summarizer] Skipping (too short): {current_url}")
        return {"page_summaries": summaries, "status_log": log, "error_log": errors}

    # Chunk long pages — run summarizer on up to 14 000 chars
    text_chunk = text[:14000]

    # ── Pass 1: core structured fields ───────────────────────────────────────
    summary = {}
    try:
        raw = call_llm(
            _CORE_PROMPT.format(url=current_url, text=text_chunk),
            model_config,
            system=_SUMMARIZER_SYSTEM,
        )
        raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        summary = json.loads(raw)
        log.append(f"[Summarizer] ✅ Core fields extracted: {summary.get('page_title', current_url)[:55]}")
    except json.JSONDecodeError as e:
        summary = {"page_title": current_url, "page_summary": raw[:3000], "raw": True}
        errors.append(f"[Summarizer] JSON parse failed (core) for {current_url}: {e}")
    except Exception as e:
        errors.append(f"[Summarizer] ❌ LLM failed (core) for {current_url}: {e}")

    # ── Pass 2: additional open-ended topics ──────────────────────────────────
    try:
        existing_keys = list(summary.keys())
        raw2 = call_llm(
            _ADDITIONAL_PROMPT.format(
                url=current_url,
                text=text_chunk,
                existing_keys=json.dumps(existing_keys),
            ),
            model_config,
            system=_SUMMARIZER_SYSTEM,
        )
        raw2 = re.sub(r"```(?:json)?", "", raw2).strip().strip("`").strip()
        additional = json.loads(raw2)
        if additional and isinstance(additional, dict):
            # Merge additional info — store under "additional_info" key
            summary["additional_info"] = additional
            log.append(
                f"[Summarizer] ✅ Additional topics found: {list(additional.keys())[:6]}"
            )
    except Exception as e:
        errors.append(f"[Summarizer] Additional pass failed for {current_url}: {e}")

    summaries[current_url] = summary
    return {"page_summaries": summaries, "status_log": log, "error_log": errors}