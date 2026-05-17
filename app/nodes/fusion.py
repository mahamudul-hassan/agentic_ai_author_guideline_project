"""
Fusion Node — merges ALL individual page summaries (core + additional_info)
into one unified knowledge base, preserving every detail found.
"""
from __future__ import annotations
import json
import re

from app.graph.state import AppState
from app.llm.router import call_llm


_FUSION_SYSTEM = (
    "You are a senior academic publishing expert. "
    "Merge multiple partial summaries of journal author guidelines into one "
    "complete, accurate, deduplicated knowledge base. Preserve ALL details — "
    "never drop or abbreviate information."
)

_FUSION_PROMPT = """Below are structured summaries extracted from multiple pages of a journal's
author guideline section. Merge them into ONE comprehensive, unified document.

Merging rules:
- DEDUPLICATE: if the same rule appears in multiple summaries, keep it once (the most complete version).
- RESOLVE CONFLICTS: if two summaries disagree, include both versions with a note.
- FILL GAPS: combine partial information from different pages.
- PRESERVE EVERYTHING: if one page has unique info not on other pages, keep it.
- DO NOT INVENT: never add information not present in the input summaries.
- ADDITIONAL INFO: each page may have an "additional_info" dict with extra topics — merge all of these too.

Individual page summaries:
{summaries_text}

Return a JSON object with ALL standard fields below PLUS one extra key "additional_sections"
which is a dict of any extra topics found in the additional_info fields of the pages.
All list values should be COMPLETE — do not truncate.

{{
  "journal_name": "<journal name>",
  "manuscript_types": ["<full description of each type>"],
  "word_limits": {{"<type>": "<exact limit with conditions>"}},
  "submission_format": "<complete file format requirements>",
  "formatting_rules": ["<complete rule with all specs>"],
  "language_requirements": "<full language and editing requirements>",
  "reference_style": "<exact style name and edition>",
  "reference_rules": ["<complete rule>"],
  "figure_requirements": ["<full spec>"],
  "table_requirements": ["<full spec>"],
  "ethics_requirements": ["<complete policy>"],
  "authorship_criteria": ["<full criteria>"],
  "conflict_of_interest": "<full policy>",
  "data_availability": "<full data policy>",
  "apc_fees": "<exact fees and conditions>",
  "open_access_policy": "<full OA policy with licence types>",
  "copyright_transfer": "<full copyright policy>",
  "cover_letter": "<full requirements>",
  "supplementary_materials": ["<full rules>"],
  "submission_process": ["<complete step-by-step>"],
  "revision_process": "<full revision policy>",
  "peer_review_type": "<full peer review description>",
  "editorial_policies": ["<all editorial policies>"],
  "important_notes": ["<all critical notes>"],
  "common_rejection_reasons": ["<reasons extracted or inferred from the guidelines>"],
  "checklist": ["<complete submission checklist item>"],
  "additional_sections": {{
    "<topic_name>": "<full details>"
  }}
}}

Return ONLY the JSON. No markdown fences.
"""


def fusion_node(state: AppState) -> dict:
    """Merge all page summaries into a unified knowledge base."""
    summaries    = state.get("page_summaries", {})
    model_config = state.get("model_config", {})
    log          = list(state.get("status_log", []))
    errors       = list(state.get("error_log", []))

    log.append(f"[Fusion] Merging {len(summaries)} page summaries...")

    if not summaries:
        errors.append("[Fusion] No summaries to merge!")
        return {"merged_summary": {}, "status_log": log, "error_log": errors}

    parts = []
    for url, s in summaries.items():
        if isinstance(s, dict):
            parts.append(f"=== {s.get('page_title', url)} ===\n{json.dumps(s, indent=2)}")
        else:
            parts.append(f"=== {url} ===\n{str(s)}")

    summaries_text = "\n\n".join(parts)

    # If too large, do a two-stage merge (batch then final)
    if len(summaries_text) > 40000:
        merged = _batched_fusion(parts, model_config, log, errors)
    else:
        merged = _single_fusion(summaries_text, model_config, log, errors)

    return {"merged_summary": merged, "status_log": log, "error_log": errors}


def _single_fusion(summaries_text: str, model_config: dict, log: list, errors: list) -> dict:
    try:
        raw = call_llm(
            _FUSION_PROMPT.format(summaries_text=summaries_text[:40000]),
            model_config,
            system=_FUSION_SYSTEM,
        )
        raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        merged = json.loads(raw)
        log.append("[Fusion] ✅ Merged summary created successfully.")
        return merged
    except json.JSONDecodeError:
        errors.append("[Fusion] Could not parse JSON — storing raw text.")
        return {"raw_fusion": raw[:5000], "parse_error": True}
    except Exception as e:
        errors.append(f"[Fusion] ❌ LLM call failed: {e}")
        return {}


def _batched_fusion(parts: list, model_config: dict, log: list, errors: list) -> dict:
    """Merge in batches of ~5 pages then do a final merge."""
    log.append("[Fusion] Large input — using batched merge strategy.")
    batch_size  = 5
    intermediates = []

    for i in range(0, len(parts), batch_size):
        batch_text = "\n\n".join(parts[i:i + batch_size])
        result = _single_fusion(batch_text[:40000], model_config, log, errors)
        if result:
            intermediates.append(json.dumps(result, indent=2))

    if not intermediates:
        return {}

    # Final merge of intermediate results
    final_text = "\n\n".join(f"=== Batch {i+1} ===\n{t}" for i, t in enumerate(intermediates))
    log.append(f"[Fusion] Final merge of {len(intermediates)} batches...")
    return _single_fusion(final_text[:40000], model_config, log, errors)