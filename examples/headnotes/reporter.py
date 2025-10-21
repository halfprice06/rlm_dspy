"""Utilities to render structured opinion outputs into PDF."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

try:  # optional
    from pydantic import BaseModel
except ImportError:  # pragma: no cover
    BaseModel = None


def _default_styles() -> dict[str, ParagraphStyle]:
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="OpinionTitle", parent=styles["Heading1"], spaceAfter=12))
    styles.add(ParagraphStyle(name="SectionHeading", parent=styles["Heading2"], spaceBefore=12, spaceAfter=6))
    styles.add(ParagraphStyle(name="BodyTextSmall", parent=styles["BodyText"], fontSize=10, leading=12))
    styles.add(ParagraphStyle(name="Citation", parent=styles["BodyText"], fontSize=9, textColor=colors.HexColor("#555555")))
    return styles


def _safe_paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    cleaned = text.replace("\n", "<br/>")
    return Paragraph(cleaned, style)


def _truncate_text(text: str, limit: int = 1400) -> str:
    stripped = text.strip()
    if len(stripped) <= limit:
        return stripped
    truncated = stripped[:limit].rsplit(" ", 1)[0].rstrip(" ,;:.-")
    return f"{truncated}…"


def _entry_area(entry: Mapping[str, object]) -> str:
    value = entry.get("area_of_law") or entry.get("topic")
    if isinstance(value, str):
        return value.strip()
    return ""


def _section_heading(entry: Mapping[str, object]) -> str:
    filename = entry.get("filename")
    case_name = entry.get("case_name") or entry.get("opinion_name") or entry.get("title")

    if isinstance(case_name, str) and case_name.strip():
        case_name = case_name.strip()
    else:
        case_name = None

    if isinstance(filename, str) and filename.strip():
        filename = filename.strip()
    else:
        filename = None

    if case_name and filename and case_name != filename:
        return f"{case_name}\n{filename}"
    if case_name:
        return case_name
    if filename:
        return filename
    return "Opinion"


def _entry_text(entry: Mapping[str, object]) -> str:
    text_candidates: list[str] = []

    for key in (
        "headnote",
        "headnote_text",
        "summary",
        "syllabus_summary",
        "syllabus",
        "holding",
        "reasoning",
    ):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            text_candidates.append(value.strip())

    if text_candidates:
        joined = "\n\n".join(text_candidates)
        return _truncate_text(joined)

    bullets = entry.get("key_points")
    if isinstance(bullets, Iterable) and not isinstance(bullets, (str, bytes)):
        bullet_lines = [f"• {str(item).strip()}" for item in bullets if str(item).strip()]
        if bullet_lines:
            return _truncate_text("\n".join(bullet_lines))

    fallback = entry.get("holding") or entry.get("reasoning") or ""
    if isinstance(fallback, str) and fallback.strip():
        return _truncate_text(fallback)

    return ""


def render_headnotes_pdf(
    output_path: Path,
    opinions: Sequence[Mapping[str, object]],
    title: str = "Supreme Court Headnotes",
) -> None:
    """Render a PDF listing headnotes grouped by opinion.

    Accepts either:
      * mappings with ``opinion_name``/``headnotes`` keys, or
      * individual headnote mappings (e.g., filename/title/headnote_text).
    """

    doc = SimpleDocTemplate(str(output_path), pagesize=LETTER, topMargin=0.75 * inch, bottomMargin=0.75 * inch)
    styles = _default_styles()
    story: list = []

    story.append(_safe_paragraph(title, styles["OpinionTitle"]))
    story.append(Spacer(1, 0.2 * inch))

    grouped: dict[str, list[Mapping[str, object]]] = {}

    for opinion in opinions:
        if not isinstance(opinion, Mapping):
            continue

        potential_headnotes = opinion.get("headnotes")
        if isinstance(potential_headnotes, Iterable) and not isinstance(potential_headnotes, (str, bytes)):
            for entry in potential_headnotes:  # type: ignore[assignment]
                if isinstance(entry, Mapping):
                    heading = _section_heading({**opinion, **entry})
                    grouped.setdefault(heading, []).append(entry)
        else:
            heading = _section_heading(opinion)
            grouped.setdefault(heading, []).append(opinion)

    if not grouped:
        story.append(_safe_paragraph("No headnotes available.", styles["BodyText"]))
        doc.build(story)
        return

    for name, headnotes in grouped.items():
        story.append(_safe_paragraph(name, styles["SectionHeading"]))

        table_data: list[list[Paragraph]] = [[
            _safe_paragraph("Area of Law", styles["BodyTextSmall"]),
            _safe_paragraph("Headnote", styles["BodyTextSmall"]),
        ]]

        for entry in headnotes:
            if not isinstance(entry, Mapping):
                continue
            area = _entry_area(entry)
            text = _entry_text(entry)
            table_data.append([
                _safe_paragraph(area, styles["BodyTextSmall"]),
                _safe_paragraph(text, styles["BodyTextSmall"]),
            ])

        table = Table(table_data, colWidths=[2.0 * inch, 5.0 * inch])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F0F0F0")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#303030")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CCCCCC")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(table)
        story.append(Spacer(1, 0.3 * inch))

    doc.build(story)


def render_summary_pdf(
    output_path: Path,
    summaries: Iterable[Mapping[str, object]],
    title: str = "Supreme Court Opinion Summaries",
) -> None:
    doc = SimpleDocTemplate(str(output_path), pagesize=LETTER, topMargin=0.75 * inch, bottomMargin=0.75 * inch)
    styles = _default_styles()
    story: list = []

    story.append(_safe_paragraph(title, styles["OpinionTitle"]))
    story.append(Spacer(1, 0.2 * inch))

    for entry in summaries:
        if not isinstance(entry, Mapping):
            continue
        name = str(entry.get("opinion_name", "Unknown opinion"))
        summary = str(entry.get("summary", ""))

        story.append(_safe_paragraph(name, styles["SectionHeading"]))
        story.append(_safe_paragraph(summary, styles["BodyText"]))
        story.append(Spacer(1, 0.2 * inch))

    doc.build(story)


def render_holdings_pdf(
    output_path: Path,
    holdings: Iterable[Mapping[str, object]],
    title: str = "Supreme Court Holdings",
) -> None:
    doc = SimpleDocTemplate(str(output_path), pagesize=LETTER, topMargin=0.75 * inch, bottomMargin=0.75 * inch)
    styles = _default_styles()
    story: list = []

    story.append(_safe_paragraph(title, styles["OpinionTitle"]))
    story.append(Spacer(1, 0.2 * inch))

    for entry in holdings:
        if not isinstance(entry, Mapping):
            continue
        name = str(entry.get("opinion_name", "Unknown opinion"))
        holdings_list = entry.get("holdings", [])

        story.append(_safe_paragraph(name, styles["SectionHeading"]))
        if not holdings_list:
            story.append(_safe_paragraph("No holdings provided.", styles["BodyText"]))
        else:
            for idx, holding in enumerate(holdings_list, start=1):
                story.append(_safe_paragraph(f"{idx}. {holding}", styles["BodyTextSmall"]))
        story.append(Spacer(1, 0.2 * inch))

    doc.build(story)


def _ensure_mapping(item: object) -> dict[str, object] | None:
    if BaseModel and isinstance(item, BaseModel):
        return item.model_dump()
    if isinstance(item, Mapping):
        return dict(item)
    return None


def _flatten_headnote_payload(payload: object) -> list[dict[str, object]]:
    flattened: list[dict[str, object]] = []

    def visit(node: object, parent_filename: str | None = None) -> None:
        mapping = _ensure_mapping(node)
        if mapping is None:
            if isinstance(node, Iterable) and not isinstance(node, (str, bytes)):
                for child in node:
                    visit(child, parent_filename)
            return

        if "area_of_law" in mapping and "headnote" in mapping:
            entry = dict(mapping)
            if not entry.get("filename") and parent_filename:
                entry["filename"] = parent_filename
            flattened.append(entry)
            return

        child_parent = mapping.get("filename") or mapping.get("opinion_name") or parent_filename
        if "headnotes" in mapping:
            headnotes_obj = mapping["headnotes"]
            if isinstance(headnotes_obj, Iterable) and not isinstance(headnotes_obj, (str, bytes)):
                for child in headnotes_obj:
                    visit(child, child_parent)
            return

        if isinstance(mapping, Mapping):
            for value in mapping.values():
                visit(value, child_parent)

    visit(payload)
    return flattened


def save_headnotes_report(value: object, output_path: Path) -> None:
    flattened = _flatten_headnote_payload(value)
    if not flattened:
        return

    normalized: list[dict[str, object]] = []
    for entry in flattened:
        if "opinion_name" not in entry:
            entry["opinion_name"] = entry.get("case_name") or entry.get("filename") or "Opinion"
        normalized.append(entry)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    render_headnotes_pdf(output_path, normalized)
