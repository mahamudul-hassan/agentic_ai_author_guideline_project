"""
Report Generator Node — converts the merged knowledge base into a
detailed, elaborated report combining paragraphs AND bullet points.
Dynamically generates sections for ALL discovered topics, not just 12.
"""
from __future__ import annotations
import json
import re
from datetime import datetime

from app.graph.state import AppState
from app.llm.router import call_llm


_REPORT_SYSTEM = (
    "You are an expert technical writer specialising in academic publishing. "
    "Write detailed, elaborated, easy-to-understand reports for researchers. "
    "Every section must combine a clear paragraph explanation with supporting bullet points. "
    "Never be vague — include all numbers, specifications, and exact requirements found."
)

_REPORT_PROMPT = """Using the merged journal author guidelines knowledge base below,
write a COMPLETE and DETAILED author guidelines report.

Knowledge base:
{knowledge}

FORMATTING RULES FOR EVERY SECTION:
Each section MUST follow this pattern:
1. A detailed explanatory PARAGRAPH (3-6 sentences) that explains the requirement in plain language,
   gives context, and helps the author understand WHY this rule exists and HOW to comply.
2. Followed by bullet points listing all specific requirements, numbers, and specs.

Do NOT write only bullet points. Do NOT write only paragraphs. ALWAYS combine both.

Write the report in Markdown with this structure:

# [Journal Name] — Author Guidelines

## 📋 Quick Summary
(A 4-6 sentence overview covering the most important requirements an author needs to know
before starting their submission. Make it practical and actionable.)

## 1. Manuscript Types & Scope
## 2. Word & Length Limits
## 3. Manuscript Formatting
## 4. Language Requirements
## 5. Reference Style & Citations
## 6. Figures & Tables
## 7. Ethics, Integrity & Compliance
## 8. Authorship & Contributor Roles
## 9. Conflict of Interest & Disclosures
## 10. Data Availability & Sharing
## 11. Submission Process
## 12. Publication Fees (APC) & Open Access
## 13. Copyright & Licensing
## 14. Peer Review Policy
## 15. Cover Letter Requirements
## 16. Supplementary Materials
## 17. Revision & Editorial Process
## 18. Editorial Policies
{extra_sections_placeholder}
## ✅ Author Submission Checklist
(A comprehensive checklist — every item an author must verify before clicking Submit.
Format as checkboxes: - [ ] item)

## ⚠️ Common Reasons for Rejection
(List reasons as bullet points, with a brief explanation of each.)

## 💡 Key Tips for This Journal
(3-5 practical tips specifically for this journal based on its requirements.)

IMPORTANT RULES:
- For each section: paragraph first, then bullets.
- Include EXACT numbers (word counts, DPI, font sizes, margins, fees) wherever available.
- If information is not in the knowledge base, write exactly:
  > *Not specified in available guidelines. Check the journal website directly.*
- Do NOT invent or guess any information.
- Keep tone professional, helpful, and author-focused.
- Extra topics found in "additional_sections" of the knowledge base must each get their own ## section.
"""

_EXTRA_SECTION_PROMPT = """For the following additional topics found in the journal guidelines,
write a detailed ## section for each using the paragraph + bullet format.

Topics to cover:
{extra_topics}

Use the same format: paragraph explanation first, then bullet points.
Return only the additional section content in Markdown (starting from ##).
"""


def report_generator_node(state: AppState) -> dict:
    """Generate the final detailed report and structured JSON."""
    merged       = state.get("merged_summary", {})
    start_url    = state.get("start_url", "")
    model_config = state.get("model_config", {})
    log          = list(state.get("status_log", []))
    errors       = list(state.get("error_log", []))

    log.append("[ReportGen] Generating final detailed report...")

    additional_sections = merged.get("additional_sections", {})

    # Build extra_sections_placeholder for the prompt
    extra_placeholder = ""
    if additional_sections:
        for topic in additional_sections.keys():
            title = topic.replace("_", " ").title()
            extra_placeholder += f"## {title}\n"

    knowledge_text = json.dumps(merged, indent=2)

    # ── Main report ───────────────────────────────────────────────────────────
    try:
        prompt = _REPORT_PROMPT.format(
            knowledge=knowledge_text[:14000],
            extra_sections_placeholder=extra_placeholder,
        )
        report_md = call_llm(prompt, model_config, system=_REPORT_SYSTEM)
    except Exception as e:
        errors.append(f"[ReportGen] LLM failed: {e}")
        report_md = _fallback_report(merged, start_url)

    # ── Extra sections pass (if additional_sections exist and weren't in main) ─
    if additional_sections and len(additional_sections) > 0:
        try:
            extra_text = json.dumps(additional_sections, indent=2)
            extra_md = call_llm(
                _EXTRA_SECTION_PROMPT.format(extra_topics=extra_text[:8000]),
                model_config,
                system=_REPORT_SYSTEM,
            )
            # Insert extra sections before the checklist
            if "## ✅ Author Submission Checklist" in report_md:
                report_md = report_md.replace(
                    "## ✅ Author Submission Checklist",
                    extra_md.strip() + "\n\n## ✅ Author Submission Checklist",
                )
            else:
                report_md += "\n\n" + extra_md.strip()
            log.append(f"[ReportGen] ✅ Added {len(additional_sections)} additional sections.")
        except Exception as e:
            errors.append(f"[ReportGen] Extra sections pass failed: {e}")

    report_json = _build_report_json(merged, start_url, report_md)
    log.append(f"[ReportGen] ✅ Report generated ({len(report_md):,} chars).")

    return {
        "final_report":      report_md,
        "final_report_json": report_json,
        "status_log":        log,
        "error_log":         errors,
    }


def _build_report_json(merged: dict, url: str, report_md: str) -> dict:
    journal_name = merged.get("journal_name", "") or _infer_from_url(url)

    sections = []
    current_title   = ""
    current_content = []

    for line in report_md.split("\n"):
        if line.startswith("## "):
            if current_title and current_content:
                sections.append({
                    "title":   current_title,
                    "content": "\n".join(current_content).strip(),
                    "bullets": [],
                })
            current_title   = line.lstrip("# ").strip()
            current_content = []
        elif current_title:
            current_content.append(line)

    if current_title and current_content:
        sections.append({
            "title":   current_title,
            "content": "\n".join(current_content).strip(),
            "bullets": [],
        })

    # Extract quick summary
    concise    = ""
    in_summary = False
    for line in report_md.split("\n"):
        if "Quick Summary" in line:
            in_summary = True
            continue
        if in_summary:
            if line.startswith("## "):
                break
            if line.strip():
                concise += line.strip() + " "

    return {
        "title":           f"{journal_name} — Author Guidelines" if journal_name else "Author Guidelines",
        "journal_url":     url,
        "concise_summary": concise.strip(),
        "sections":        sections,
        "checklist":       merged.get("checklist", []),
        "generated_at":    datetime.now().strftime("%B %d, %Y"),
    }


def _fallback_report(merged: dict, url: str) -> str:
    lines = [f"# Author Guidelines\n\nSource: {url}\n"]
    for key, value in merged.items():
        if key == "additional_sections":
            continue
        title = key.replace("_", " ").title()
        lines.append(f"\n## {title}\n")
        if isinstance(value, list):
            lines.extend(f"- {item}" for item in value if item)
        elif isinstance(value, dict):
            lines.extend(f"- **{k}**: {v}" for k, v in value.items())
        elif value:
            lines.append(str(value))

    # Additional sections
    additional = merged.get("additional_sections", {})
    if additional:
        for topic, content in additional.items():
            title = topic.replace("_", " ").title()
            lines.append(f"\n## {title}\n")
            if isinstance(content, list):
                lines.extend(f"- {item}" for item in content if item)
            elif isinstance(content, dict):
                lines.extend(f"- **{k}**: {v}" for k, v in content.items())
            elif content:
                lines.append(str(content))

    return "\n".join(lines)


def _infer_from_url(url: str) -> str:
    try:
        from urllib.parse import urlparse
        netloc = urlparse(url).netloc
        return netloc.replace("www.", "").split(".")[0].title()
    except Exception:
        return ""