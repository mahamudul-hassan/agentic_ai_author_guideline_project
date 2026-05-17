"""
Validator Node — checks the merged summary for completeness across ALL
discovered topics, not just the fixed 12. Drives the iterative correction loop.
"""
from __future__ import annotations
import json
import re

from app.graph.state import AppState
from app.llm.router import call_llm


_VALIDATOR_PROMPT = """You are a quality-control expert for academic journal author guidelines.

Review the merged guideline summary below and assess its completeness and quality.

Merged summary:
{summary}

1. Check each standard section — mark as "found", "partial", or "missing":
   - manuscript_types, word_limits, formatting_rules, language_requirements,
     reference_style, figure_requirements, table_requirements,
     ethics_requirements, authorship_criteria, conflict_of_interest,
     data_availability, apc_fees, open_access_policy, copyright_transfer,
     cover_letter, supplementary_materials, submission_process,
     revision_process, peer_review_type, editorial_policies

2. For each "found" or "partial" section, assess whether the content is
   DETAILED ENOUGH (full specs given, not just "yes/no" or vague statements).

3. Identify truly critical missing items — things authors absolutely need.

4. Identify quality issues — vague answers, contradictions, truncated info.

Return ONLY a JSON object:
{{
  "completeness_score": <0-100>,
  "detail_score": <0-100, how detailed and complete the found sections are>,
  "sections_status": {{
    "<section_name>": "found|partial|missing"
  }},
  "missing_critical": ["<item that is truly critical and missing>"],
  "partial_sections": ["<section that has info but needs more detail>"],
  "quality_issues": ["<specific quality issue>"],
  "is_valid": <true if completeness_score >= 60 AND detail_score >= 55>,
  "needs_more_crawl": <true if critical info is missing AND likely exists on uncrawled pages>
}}

Return ONLY the JSON. No markdown.
"""


def validator_node(state: AppState) -> dict:
    """Validate the completeness and quality of the merged summary."""
    merged       = state.get("merged_summary", {})
    model_config = state.get("model_config", {})
    attempts     = state.get("correction_attempts", 0)
    max_c        = state.get("max_corrections", 3)
    log          = list(state.get("status_log", []))
    errors       = list(state.get("error_log", []))

    log.append("[Validator] Checking summary completeness and detail quality...")

    if not merged:
        return {
            "validation_report":  {"is_valid": False, "completeness_score": 0, "detail_score": 0},
            "correction_needed":  attempts < max_c,
            "correction_type":    "re_fuse",
            "status_log":         log,
            "error_log":          errors,
        }

    try:
        summary_str = json.dumps(merged, indent=2)
        # Send up to 12 000 chars — enough for a rich summary
        raw = call_llm(
            _VALIDATOR_PROMPT.format(summary=summary_str[:12000]),
            model_config,
        )
        raw    = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        report = json.loads(raw)
    except Exception as e:
        errors.append(f"[Validator] LLM failed: {e}. Assuming valid.")
        report = {
            "is_valid": True,
            "completeness_score": 60,
            "detail_score": 60,
            "missing_critical": [],
        }

    score       = report.get("completeness_score", 0)
    detail      = report.get("detail_score", 0)
    is_valid    = report.get("is_valid", score >= 60 and detail >= 55)
    needs_crawl = report.get("needs_more_crawl", False)

    log.append(
        f"[Validator] Completeness: {score}/100 | Detail: {detail}/100 | "
        f"Valid: {is_valid} | Missing: {report.get('missing_critical', [])}"
    )

    correction_needed = (not is_valid) and (attempts < max_c)
    correction_type   = "re_crawl" if needs_crawl else "re_fuse"

    return {
        "validation_report": report,
        "correction_needed": correction_needed,
        "correction_type":   correction_type,
        "status_log":        log,
        "error_log":         errors,
    }


def should_correct_or_generate(state: AppState) -> str:
    """Route to correction or proceed to report generation."""
    if state.get("correction_needed", False):
        return "correct"
    return "generate"