"""
Correction Node — prepares a targeted correction pass based on what
the validator flagged as missing or low-quality.
Increments correction_attempts and decides whether to re-crawl or re-fuse.
"""
from __future__ import annotations
from app.graph.state import AppState


def correction_node(state: AppState) -> dict:
    """Prepare for a targeted correction pass."""
    attempts        = state.get("correction_attempts", 0) + 1
    correction_type = state.get("correction_type", "re_fuse")
    validation      = state.get("validation_report", {})
    queue           = list(state.get("url_queue", []))
    log             = list(state.get("status_log", []))

    missing  = validation.get("missing_critical", [])
    partial  = validation.get("partial_sections", [])
    score    = validation.get("completeness_score", 0)
    detail   = validation.get("detail_score", 0)

    log.append(
        f"[Correction] Attempt {attempts} — type: {correction_type} | "
        f"Completeness: {score}/100 | Detail: {detail}/100 | "
        f"Missing: {missing} | Needs more detail: {partial}"
    )

    if correction_type == "re_crawl" and not queue:
        log.append("[Correction] No URLs left to crawl — switching to re_fuse.")
        correction_type = "re_fuse"

    return {
        "correction_attempts": attempts,
        "correction_type":     correction_type,
        "correction_needed":   False,
        "status_log":          log,
    }


def correction_route(state: AppState) -> str:
    """After correction: go back to crawl or re-fuse."""
    return "crawl" if state.get("correction_type") == "re_crawl" else "fuse"