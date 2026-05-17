"""
PDF report generator using ReportLab.
Takes the structured final_report_json and produces a styled PDF.
"""
from __future__ import annotations
import os
from datetime import datetime
from typing import Dict

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    HRFlowable,
    PageBreak,
    KeepTogether,
    ListFlowable,
    ListItem,
)
from reportlab.platypus.tableofcontents import TableOfContents


# ── Colour palette ────────────────────────────────────────────────────────────
NAVY   = colors.HexColor("#1a237e")
TEAL   = colors.HexColor("#00695c")
LIGHT  = colors.HexColor("#e8eaf6")
GREY   = colors.HexColor("#546e7a")
WHITE  = colors.white
BLACK  = colors.HexColor("#212121")


def _build_styles():
    base = getSampleStyleSheet()

    styles = {
        "title": ParagraphStyle(
            "ReportTitle", parent=base["Title"],
            fontSize=26, textColor=NAVY, spaceAfter=6,
            alignment=TA_CENTER, fontName="Helvetica-Bold",
        ),
        "subtitle": ParagraphStyle(
            "Subtitle", parent=base["Normal"],
            fontSize=12, textColor=GREY, spaceAfter=20,
            alignment=TA_CENTER,
        ),
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"],
            fontSize=16, textColor=NAVY, spaceBefore=18, spaceAfter=6,
            fontName="Helvetica-Bold", borderPad=4,
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"],
            fontSize=13, textColor=TEAL, spaceBefore=12, spaceAfter=4,
            fontName="Helvetica-Bold",
        ),
        "body": ParagraphStyle(
            "Body", parent=base["Normal"],
            fontSize=10, textColor=BLACK, spaceAfter=6,
            alignment=TA_JUSTIFY, leading=15,
        ),
        "bullet": ParagraphStyle(
            "Bullet", parent=base["Normal"],
            fontSize=10, textColor=BLACK, spaceAfter=4,
            leftIndent=20, leading=14,
        ),
        "note": ParagraphStyle(
            "Note", parent=base["Normal"],
            fontSize=9, textColor=GREY, spaceAfter=4,
            leftIndent=10, italics=True,
        ),
        "footer": ParagraphStyle(
            "Footer", parent=base["Normal"],
            fontSize=8, textColor=GREY, alignment=TA_CENTER,
        ),
    }
    return styles


def _add_header_footer(canvas, doc):
    """Page header and footer."""
    canvas.saveState()
    w, h = A4

    # Top bar
    canvas.setFillColor(NAVY)
    canvas.rect(0, h - 0.5 * inch, w, 0.5 * inch, fill=True, stroke=False)
    canvas.setFillColor(WHITE)
    canvas.setFont("Helvetica-Bold", 9)
    canvas.drawString(0.75 * inch, h - 0.32 * inch, "Journal Author Guidelines")
    canvas.drawRightString(w - 0.75 * inch, h - 0.32 * inch,
                           f"Generated {datetime.now().strftime('%Y-%m-%d')}")

    # Bottom bar
    canvas.setFillColor(LIGHT)
    canvas.rect(0, 0, w, 0.35 * inch, fill=True, stroke=False)
    canvas.setFillColor(GREY)
    canvas.setFont("Helvetica", 8)
    canvas.drawCentredString(w / 2, 0.12 * inch, f"Page {doc.page}")

    canvas.restoreState()


def generate_pdf(report_data: dict, output_path: str) -> str:
    """
    Generate a PDF from structured report data.

    report_data keys (all optional except 'title'):
        title       : str
        journal_url : str
        concise_summary : str
        sections    : list of {"title": str, "content": str, "bullets": [str]}
        checklist   : list of str
        generated_at: str
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    styles = _build_styles()

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=1.0 * inch,
        bottomMargin=0.6 * inch,
    )

    story = []

    # ── Cover section ────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.5 * inch))
    story.append(Paragraph(report_data.get("title", "Author Guidelines"), styles["title"]))

    url = report_data.get("journal_url", "")
    if url:
        story.append(Paragraph(f'<a href="{url}" color="#1a237e">{url}</a>', styles["subtitle"]))

    story.append(Paragraph(
        f"Generated on {report_data.get('generated_at', datetime.now().strftime('%B %d, %Y'))}",
        styles["subtitle"]
    ))

    story.append(HRFlowable(width="100%", thickness=2, color=NAVY, spaceAfter=12))

    # ── Concise summary ──────────────────────────────────────────────────────
    concise = report_data.get("concise_summary", "")
    if concise:
        story.append(Paragraph("Quick Summary", styles["h1"]))
        for para in concise.split("\n"):
            if para.strip():
                story.append(Paragraph(para.strip(), styles["body"]))
        story.append(Spacer(1, 0.2 * inch))

    # ── Detailed sections ────────────────────────────────────────────────────
    sections = report_data.get("sections", [])
    for section in sections:
        title = section.get("title", "")
        content = section.get("content", "")
        bullets = section.get("bullets", [])

        block = []
        block.append(Paragraph(title, styles["h1"]))
        block.append(HRFlowable(width="100%", thickness=1, color=LIGHT, spaceAfter=6))

        if content:
            for para in content.split("\n"):
                para = para.strip()
                if para.startswith("##"):
                    block.append(Paragraph(para.lstrip("#").strip(), styles["h2"]))
                elif para.startswith("- ") or para.startswith("* "):
                    block.append(Paragraph(f"• {para[2:].strip()}", styles["bullet"]))
                elif para:
                    block.append(Paragraph(para, styles["body"]))

        if bullets:
            for b in bullets:
                if b.strip():
                    block.append(Paragraph(f"• {b.strip()}", styles["bullet"]))

        story.append(KeepTogether(block[:4]))  # keep first few lines together
        story.extend(block[4:])
        story.append(Spacer(1, 0.15 * inch))

    # ── Author checklist ─────────────────────────────────────────────────────
    checklist = report_data.get("checklist", [])
    if checklist:
        story.append(PageBreak())
        story.append(Paragraph("Author Submission Checklist", styles["h1"]))
        story.append(HRFlowable(width="100%", thickness=1, color=TEAL, spaceAfter=8))
        for item in checklist:
            story.append(Paragraph(f"☐  {item}", styles["bullet"]))
        story.append(Spacer(1, 0.2 * inch))

    # Build PDF
    doc.build(story, onFirstPage=_add_header_footer, onLaterPages=_add_header_footer)
    return output_path


def report_json_to_pdf_data(final_report_json: dict, start_url: str = "") -> dict:
    """Convert the agent's final_report_json to pdf_generator input format."""
    sections = []
    for key, value in final_report_json.items():
        if key in ("title", "journal_url", "concise_summary", "checklist"):
            continue
        if isinstance(value, str) and value:
            sections.append({"title": key.replace("_", " ").title(), "content": value, "bullets": []})
        elif isinstance(value, list):
            sections.append({
                "title": key.replace("_", " ").title(),
                "content": "",
                "bullets": [str(b) for b in value],
            })
        elif isinstance(value, dict):
            content = "\n".join(f"**{k}**: {v}" for k, v in value.items())
            sections.append({"title": key.replace("_", " ").title(), "content": content, "bullets": []})

    return {
        "title": final_report_json.get("title", "Journal Author Guidelines"),
        "journal_url": start_url,
        "concise_summary": final_report_json.get("concise_summary", ""),
        "sections": sections,
        "checklist": final_report_json.get("checklist", []),
        "generated_at": datetime.now().strftime("%B %d, %Y"),
    }
