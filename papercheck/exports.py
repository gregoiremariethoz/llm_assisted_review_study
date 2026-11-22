"""Compact PDF export of saved reports, optionally followed by the original publication.

Called by the API's export endpoint (api.py) for the UI's download button; uses report_digest and
report_labels like the UI does. No model calls, source edits or remote retrieval.
"""

import io
import re
import threading
import zipfile
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

import reportlab
from pypdf import PdfReader, PdfWriter
from pypdf.errors import PdfReadError
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import LongTable, Paragraph, SimpleDocTemplate, Spacer, TableStyle

from .models import RunReport
from .report_digest import (
    DISCLAIMER,
    claim_name,
    closest_work,
    key_evidence,
    ordered,
    reference_digest,
    reference_name,
    reference_short,
    synopsis,
    verdict,
)
from .report_labels import COLORS, concern_level, status_color

# reportlab's font registry is global; exports may run in several threads at once.
FONT_LOCK = threading.Lock()


def duration(seconds):
    """Format a run duration as "1h 2m 3s" or "2m 3s"; "Not recorded" for None."""
    if seconds is None:
        return "Not recorded"
    seconds = max(0, round(seconds))
    hours, remaining = divmod(seconds, 3600)
    minutes, seconds = divmod(remaining, 60)
    return f"{hours}h {minutes}m {seconds}s" if hours else f"{minutes}m {seconds}s"


def register_fonts():
    """Register a Unicode TrueType font as "PaperCheck" (regular/bold) once per process.

    Tries Windows Arial, then DejaVu, then reportlab's bundled Vera; also registers a symbol font
    when one is found. Raises ValueError if no usable font exists.
    """
    with FONT_LOCK:
        if "PaperCheck" in pdfmetrics.getRegisteredFontNames():
            return
        folders = [
            (Path("C:/Windows/Fonts"), "arial.ttf", "arialbd.ttf"),
            (Path("/usr/share/fonts/truetype/dejavu"), "DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
            (Path(reportlab.__file__).parent / "fonts", "Vera.ttf", "VeraBd.ttf"),
        ]
        for folder, normal, bold in folders:
            if (folder / normal).exists() and (folder / bold).exists():
                pdfmetrics.registerFont(TTFont("PaperCheck", str(folder / normal)))
                pdfmetrics.registerFont(TTFont("PaperCheck-Bold", str(folder / bold)))
                pdfmetrics.registerFontFamily(
                    "PaperCheck",
                    normal="PaperCheck",
                    bold="PaperCheck-Bold",
                    italic="PaperCheck",
                    boldItalic="PaperCheck-Bold",
                )
                for symbol_path in (
                    Path("C:/Windows/Fonts/seguisym.ttf"),
                    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                ):
                    if symbol_path.exists():
                        pdfmetrics.registerFont(TTFont("PaperCheck-Symbols", str(symbol_path)))
                        break
                return
        raise ValueError("No Unicode PDF font is available")


def pdf_text(value):
    """Escape plain text and use an embedded symbol font for missing math glyphs."""
    normal = pdfmetrics.getFont("PaperCheck").face.charWidths
    symbols = (
        pdfmetrics.getFont("PaperCheck-Symbols").face.charWidths
        if "PaperCheck-Symbols" in pdfmetrics.getRegisteredFontNames()
        else {}
    )
    parts = []
    for char in str(value):
        if ord(char) in normal or char in "\n\t\r":
            parts.append(escape(char))
        elif ord(char) in symbols:
            parts.append('<font name="PaperCheck-Symbols">' + escape(char) + "</font>")
        else:
            parts.append(f"[character U+{ord(char):04X} unavailable]")
    return "".join(parts)


def report_pdf(report: RunReport, store=None) -> bytes:
    """Render one saved report as PDF bytes.

    Sections follow the UI: header and summary, 0 Parsing, 1 Falsification of claims (most serious
    verdicts first), 2 Relevance of the citations, 3 General LLM assessment, then limitations.
    `store` is accepted for the caller's convenience and not used.
    """
    register_fonts()
    result, paper, run = report.result, report.paper, report.run
    styles = getSampleStyleSheet()
    for style in styles.byName.values():
        style.fontName = "PaperCheck"
    body = ParagraphStyle(
        "PaperBody",
        fontName="PaperCheck",
        fontSize=9,
        leading=13,
        spaceAfter=6,
        alignment=TA_LEFT,
        splitLongWords=True,
    )
    small = ParagraphStyle(
        "PaperSmall", parent=body, fontSize=8, leading=11, textColor=colors.HexColor("#475569")
    )
    title = ParagraphStyle(
        "PaperTitle", parent=body, fontName="PaperCheck-Bold", fontSize=19, leading=24, spaceAfter=12
    )
    heading = ParagraphStyle(
        "PaperHeading",
        parent=body,
        fontName="PaperCheck-Bold",
        fontSize=13,
        leading=17,
        spaceBefore=14,
        spaceAfter=7,
        keepWithNext=True,
    )
    subheading = ParagraphStyle("PaperSubheading", parent=heading, fontSize=10, leading=14, spaceBefore=9)
    story = []

    def para(text, style=body):
        """Append a paragraph, skipping empty text and removing control and invisible characters."""
        if text is not None and str(text).strip():
            clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad\u200b]", "", str(text))
            # Unicode hyphens and dashes become "-" so they render in every embedded font.
            clean = re.sub(r"[\u2010-\u2015]", "-", clean)
            story.append(Paragraph(pdf_text(clean).replace("\n", "<br/>"), style))

    def url(label, address):
        """Append a clickable link, only for http(s) addresses."""
        if address and urlsplit(address).scheme in {"https", "http"}:
            story.append(
                Paragraph(
                    f'<link href="{escape(address, quote=True)}" color="#0369a1">{pdf_text(label)}</link>',
                    small,
                )
            )

    sources = {s.source_id: s for s in result.sources}
    manuscript = {"manuscript_" + c.chunk_id: c for c in paper.chunks}
    candidates = {c.candidate_id: c for c in result.candidates}

    def source_label(source_id):
        """Describe where a quoted passage comes from: an earlier work (title, page) or a manuscript page."""
        source, chunk = sources.get(source_id), manuscript.get(source_id)
        if source:
            candidate = candidates.get(source.candidate_id)
            name = candidate.title if candidate else source.candidate_id
            return name + (f", source p. {source.location.page}" if source.location else ", abstract")
        if chunk:
            return f"manuscript p. {chunk.location.page}"
        return source_id

    def shorten(text, limit=400):
        """Collapse whitespace and cut at a word boundary after `limit` characters."""
        text = " ".join(str(text).split())
        return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."

    # Header: what was reviewed, how, and whether anything is missing.
    para("PaperChecker | Scientific claim review", small)
    para(paper.title, title)
    para(", ".join(paper.authors), small)
    if paper.doi:
        url("DOI: " + paper.doi, "https://doi.org/" + paper.doi)
    elapsed = run.elapsed_seconds if run.elapsed_seconds is not None else result.timings.get("total")
    para(
        f"Analysis {run.created_at.date()} | {result.model_id or 'model not recorded'} | "
        f"depth: {run.config.analysis_depth.replace('_', ' ')} | originality cutoff: before "
        f"{run.config.cutoff} | duration {duration(elapsed)} | run {run.run_id[:8]}",
        small,
    )
    if run.config.mode == "demo":
        para("DEMO REPORT: synthetic examples; no scientific assessment performed.", subheading)
    # Reports from the older checker are shown as saved, with a notice, never re-scored.
    elif result.checker != "falsification_v2":
        para(
            "LEGACY REPORT: original classifications and estimates retained. This report has not been reassessed using falsification_v2.",
            subheading,
        )
    if result.assessment_status == "incomplete":
        para(
            "INCOMPLETE ANALYSIS: some evidence searches or assessments could not complete. Missing assessments are not scientific findings.",
            subheading,
        )
        for reason in result.incomplete_reasons:
            para("- " + reason)
    para("Summary", heading)
    para(synopsis(result))
    if result.review_scope == "abstracts_only":
        para("External evidence was limited to abstracts.", small)
    elif result.review_scope == "abstract_first":
        para("External evidence started from abstracts, with targeted full texts for unresolved claims.", small)

    name = paper.filename
    para(f"0) Parsing of the article file {name}", heading)
    para(
        f"{paper.page_count} PDF pages; {len(paper.chunks)} located text blocks; "
        f"{len(paper.references)} bibliography entries; DOI: {paper.doi or 'not identified'}.",
        small,
    )
    pub = paper.publication_date
    para(
        "Publication date: "
        + (f"{pub.earliest}" + (f" to {pub.latest}" if pub.earliest != pub.latest else "") + f" ({pub.source})"
           if pub else "not recorded")
        + f". Originality cutoff: works strictly before {run.config.cutoff}.",
        small,
    )
    if paper.citation_metrics:
        para(
            "Citations received: "
            + "; ".join(
                f"{m.provider} {m.cited_by_count if m.cited_by_count is not None else 'unavailable'} "
                f"(retrieved {m.retrieved_at.date()})"
                for m in paper.citation_metrics
            ),
            small,
        )
    for warning in [*paper.warnings, *paper.date_conflicts]:
        para(warning, small)

    # Section 1: one block per claim, most serious verdict first.
    para(f"1) Falsification of claims identified in {name}", heading)
    for a in ordered(result.assessments):
        c = a.claim
        label = verdict(a)
        para(f"{claim_name(c.claim_id)}. {c.normalized_claim}", subheading)
        level = concern_level(label)
        para(
            label + (f" (observed concern {level}/2)" if level is not None else ""),
            ParagraphStyle(
                "Verdict",
                parent=body,
                fontName="PaperCheck-Bold",
                textColor=colors.HexColor(COLORS[status_color(label)]),
            ),
        )
        para(f"“{shorten(c.verbatim_text, 500)}” (manuscript p. {c.location.page})", small)
        review = a.falsification
        f = review.finding if review else None
        if f:
            para(f.rationale)
            for q in key_evidence(f):
                para(f"“{shorten(q.source_text, 300)}” ({source_label(q.source_id)})", small)
            if f.proposed_tests:
                para("Proposed test (not executed): " + f.proposed_tests[0].description, small)
            demonstration = getattr(f, "demonstration", None)  # only in reports made before October 2026
            if demonstration:
                para("Demonstration: " + demonstration.judgment, small)
        # No finding: show why (error or a clarification request); without a falsification
        # review at all (older reports), show the comparison summary.
        elif review:
            para(review.error or (c.falsification_plan.clarification if c.falsification_plan else None))
        else:
            para(a.summary)
        if a.citation_support and a.citation_support.findings:
            para(
                "Citation support: "
                + "; ".join(
                    (reference_name(cf.reference_id) + ": " if cf.reference_id else "")
                    + cf.verdict.value.lower()
                    for cf in a.citation_support.findings
                ),
                small,
            )
        if review:
            closest = closest_work(a, candidates)
            para(
                "Earlier work: "
                + a.classification.value
                + (". Closest: " + "; ".join(closest) if closest else "."),
                small,
            )

    if result.methods:
        para("Study design and inference", subheading)
        if result.methods.status == "incomplete":
            para(result.methods.error, small)
        if result.methods.finding:
            for item in result.methods.finding.observations:
                para(f"- {item.title}: {shorten(item.implication, 180)}", small)

    # Section 2: counts by relevance band, then only the references that need attention.
    para(f"2) Relevance of the citations in {name}", heading)
    if result.references:
        summary, flagged = reference_digest(result.references)
        para(summary)
        if flagged:
            para("Needing attention (low relevance or not assessed):", small)
            for ref in flagged:
                para("- " + shorten(reference_short(ref), 300), small)
    else:
        para("Reference relevance was not assessed in this saved report.", small)

    # Section 3 appears only when the optional general assessment was run or explicitly skipped.
    general = result.general_llm
    if general and general.status == "skipped":
        para(f"3) General LLM assessment of {name}", heading)
        para("Not requested for this analysis.", small)
    elif general:
        para(f"3) General LLM assessment of {name}", heading)
        para(
            f"Separate opinion of {general.model_id}, not independently verified; it does not change the findings above.",
            small,
        )
        para(general.error)
        if general.finding:
            para(general.finding.overview)
            if general.finding.claims:
                table_rows = [[Paragraph(label, small) for label in ("Claim", "Finding", "Reason")]]
                for item in general.finding.claims:
                    table_rows.append(
                        [
                            Paragraph(pdf_text(value), small)
                            for value in (item.claim, item.finding, shorten(item.evidence, 300))
                        ]
                    )
                table = LongTable(
                    table_rows, colWidths=[62 * mm, 30 * mm, 78 * mm], repeatRows=1, splitInRow=1
                )
                table.setStyle(
                    TableStyle(
                        [
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
                            ("TOPPADDING", (0, 0), (-1, -1), 4),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ]
                    )
                )
                story.append(table)

    para("Limitations", heading)
    para(DISCLAIMER + " Experiments and code have not been reproduced by PaperChecker.", small)
    para("Original publication SHA-256: " + paper.sha256, small)
    story.append(Spacer(1, 5 * mm))
    output = io.BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title=paper.title,
        author="PaperChecker",
        pageCompression=1,
    )

    def footer(canvas, doc):
        """Draw the run id and page number at the bottom of every page."""
        canvas.saveState()
        canvas.setFont("PaperCheck", 8)
        canvas.setFillColor(colors.HexColor("#475569"))
        canvas.drawString(20 * mm, 12 * mm, "PaperChecker | " + run.run_id[:8])
        canvas.drawRightString(A4[0] - 20 * mm, 12 * mm, f"Report page {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()


def export_pdf(store, run_ids: list[str], include_publication=False):
    """Export finished reports; return (bytes, media type, file name).

    One report gives a PDF; several give a ZIP of PDFs. With `include_publication` the stored
    original PDF is appended after each report. Raises ValueError for unfinished or missing runs.
    """
    ids = list(dict.fromkeys(run_ids))
    if not ids:
        raise ValueError("Select at least one saved report")
    exports = []
    # Snapshot/generate while holding the same lock as cleanup, so a selected report cannot disappear.
    with store.lock:
        for run_id in ids:
            state = store.run(run_id)
            if state.status in {"queued", "running"}:
                raise ValueError(f"Analysis {run_id} has not finished")
            report = store.report(run_id)
            original = store.document_path(report.paper.sha256)
            if include_publication and not original.is_file():
                raise ValueError(
                    f"Original publication missing for {report.paper.filename}; choose Report only"
                )
            document = report_pdf(report, store)
            writer = PdfWriter()
            writer.append(PdfReader(io.BytesIO(document)), outline_item="PaperChecker report")
            if include_publication:
                try:
                    writer.append(
                        PdfReader(str(original)), outline_item="Original publication", import_outline=True
                    )
                except PdfReadError as exc:
                    raise ValueError(
                        f"Original publication cannot be read for {report.paper.filename}; choose Report only"
                    ) from exc
            writer.add_metadata({"/Title": report.paper.title + " - PaperChecker", "/Author": "PaperChecker"})
            output = io.BytesIO()
            writer.write(output)
            stem = (
                re.sub(r"[^a-zA-Z0-9_-]+", "-", Path(report.paper.filename).stem).strip("-")[:70] or "paper"
            )
            filename = f"{stem}-{run_id}{'-with-publication' if include_publication else '-report'}.pdf"
            exports.append((filename, output.getvalue()))
    if len(exports) == 1:
        name, content = exports[0]
        return content, "application/pdf", name
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for filename, content in exports:
            archive.writestr(filename, content)
    return output.getvalue(), "application/zip", "paperchecker-reports.zip"
