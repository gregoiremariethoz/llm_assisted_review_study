"""PDF export of demonstration and partial methods sections, and math symbols."""

import io
from datetime import date

from pypdf import PdfReader

from papercheck.exports import export_pdf
from papercheck.models import (
    CheckResult,
    ClaimAssessment,
    Classification,
    Coverage,
    DemonstrationConclusion,
    EvidenceQuote,
    FalsificationAssessment,
    FalsificationVerdict,
    MethodObservation,
    MethodsAssessment,
    MethodsConclusion,
    RunConfig,
    RunReport,
    RunState,
    ScientificConclusion,
)
from papercheck.storage import Store


def layout_report(store, paper, pdf_bytes, claim):
    store.save_document(pdf_bytes)
    store.save_paper(paper)
    chunk = next(c for c in paper.chunks if c.role == "body" and len(c.text) > 30)
    quote = EvidenceQuote(source_id="manuscript_" + chunk.chunk_id, source_text=chunk.text)
    d = DemonstrationConclusion(
        judgment="Partially demonstrated",
        rationale="LAYOUT TEST: synthetic scoped assessment.",
        demonstrated_statement="Reported result within a limited benchmark",
        conditions=["Synthetic example only"],
        evidence=[quote],
        test_or_derivation="A reported comparison; not executed by PaperChecker",
        uncertainty="Sampling uncertainty remains unresolved",
        independent_evidence=[],
        independence_limits="No independent replication examined",
        remaining_gaps=["Broader conditions remain untested"],
    )
    finding = ScientificConclusion(
        verdict=FalsificationVerdict.NO_COUNTEREVIDENCE,
        rationale="LAYOUT TEST: synthetic scoped assessment.",
        supporting_evidence=[quote],
        challenging_evidence=[],
        scope_matches=True,
        scope_mismatch="",
        alternative_explanations=[],
        test_quality="Synthetic layout fixture only.",
        decisive_test_missing=False,
        visual_observations=[],
        proposed_tests=[],
        limitations=[],
        demonstration=d,
    )
    a = ClaimAssessment(
        claim=claim,
        classification=Classification.INSUFFICIENT,
        confidence=0,
        summary="Synthetic originality example",
        supported_novelty_types=[],
        closest_prior_work=[],
        comparisons=[],
        coverage=Coverage(),
        uncited_prior_work=[],
        falsification=FalsificationAssessment(status="complete", finding=finding),
    )
    methods = MethodsAssessment(
        status="incomplete",
        error="Another observation failed validation; this one is retained.",
        finding=MethodsConclusion(
            observations=[
                MethodObservation(
                    title="Scoped comparison – Grégoire",
                    category="clarification",
                    evidence=[quote],
                    implication="This synthetic example checks Unicode and pagination. " * 25,
                    countercheck="The limitations are acknowledged.",
                    suggested_check="Repeat the comparison under specified conditions.",
                )
            ],
            scope="Layout fixture only",
            missing_materials=["Supplementary measurements"],
        ),
    )
    report = RunReport(
        schema_version="2.1",
        run=RunState(
            run_id="layout",
            config=RunConfig(paper_id=paper.paper_id, cutoff=date(2020, 1, 1), mode="demo"),
            status="completed",
        ),
        paper=paper,
        result=CheckResult(
            checker="falsification_v2",
            assessment_status="demo",
            assessments=[a],
            candidates=[],
            sources=[],
            summary="LAYOUT TEST — SYNTHETIC DATA",
            counts={},
            limitations=["No scientific evaluation was performed"],
            methods=methods,
        ),
    )
    store.complete_report(report)
    return report


def test_demonstration_and_partial_methods_export_in_both_modes(settings, paper, pdf_bytes, claim):
    store = Store(settings.data_dir)
    layout_report(store, paper, pdf_bytes, claim)
    content, _, _ = export_pdf(store, ["layout"])
    doc = PdfReader(io.BytesIO(content))
    text = "\n".join(page.extract_text() for page in doc.pages)
    for expected in [
        "Partially demonstrated",
        "Study design and inference",
        "Another observation failed validation",
        "Grégoire",
        "not been reproduced",
    ]:
        assert expected in text
    combined, _, _ = export_pdf(store, ["layout"], True)
    assert len(PdfReader(io.BytesIO(combined)).pages) == len(doc.pages) + paper.page_count


def test_mathematical_symbol_is_embedded_without_missing_glyph():
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph

    from papercheck.exports import pdf_text, register_fonts

    register_fonts()
    out = io.BytesIO()
    pdf = canvas.Canvas(out)
    text = Paragraph(
        pdf_text("Approximately \u223c 450000 km2"), ParagraphStyle("math", fontName="PaperCheck")
    )
    text.wrap(400, 100)
    text.drawOn(pdf, 50, 700)
    pdf.save()
    result = PdfReader(io.BytesIO(out.getvalue())).pages[0].extract_text()
    assert "\u223c" in result and "\x00" not in result
