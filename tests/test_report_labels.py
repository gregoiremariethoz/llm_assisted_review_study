"""Verdict colours, concern scores and the compact digest shared by the UI and PDF."""

import pytest

from papercheck.report_labels import concern_level, status_color


@pytest.mark.parametrize(
    "label,color,level",
    [
        ("Contradicted", "red", 2),
        ("Overstated", "orange", 1),
        ("No counterevidence found in evidence examined", "blue", 0),
        ("Further testing required", "blue", None),
        ("Incomplete", "gray", None),
        ("Requires clarification", "gray", None),
    ],
)
def test_scientific_findings_are_separate_from_uncertainty(label, color, level):
    assert status_color(label) == color
    assert concern_level(label) == level


def test_zero_recorded_contradictions_does_not_color_individual_claim_as_verified():
    assert status_color("Contradicted", 0) == "green"
    assert status_color("Contradicted", 1) == "red"
    assert status_color("No counterevidence found") == "blue"


def test_compact_report_digest_orders_and_counts(settings, paper, claim):
    from papercheck.models import (
        CheckResult,
        ClaimAssessment,
        Classification,
        Coverage,
        FalsificationAssessment,
        FalsificationConclusion,
        Reference,
        ReferenceAssessment,
    )
    from papercheck.report_digest import ordered, reference_digest, synopsis, verdict

    def assessed(claim_id, label):
        finding = FalsificationConclusion(
            verdict=label, rationale="r", supporting_evidence=[], challenging_evidence=[], scope_matches=True,
            scope_mismatch="", alternative_explanations=[], test_quality="", visual_observations=[],
            proposed_tests=[], limitations=[],
        )  # an older-report finding: no demonstration field
        return ClaimAssessment(
            claim=claim.model_copy(update={"claim_id": claim_id}), classification=Classification.INSUFFICIENT,
            confidence=0, summary="", supported_novelty_types=[], closest_prior_work=[], comparisons=[],
            coverage=Coverage(), uncited_prior_work=[],
            falsification=FalsificationAssessment(status="complete", finding=finding),
        )

    items = [assessed("C1", "No counterevidence found in evidence examined"), assessed("C2", "Contradicted")]
    result = CheckResult(assessments=items, candidates=[], sources=[], summary="", counts={}, limitations=[])
    assert [verdict(a) for a in ordered(result.assessments)] == ["Contradicted", "No counterevidence found in evidence examined"]
    assert synopsis(result).startswith("2 claims assessed: 1 contradicted; 1 no counterevidence")

    def ref(i, score, method="model"):
        return ReferenceAssessment(
            reference=Reference(reference_id=f"R{i}", raw_text="x"), contexts=[], relevance_score=score,
            score_method=method, role="background", rationale="r",
        )

    summary, flagged = reference_digest([ref(1, 80), ref(2, 20), ref(3, 50, "unassessed")])
    assert summary == "3 references: 1 high relevance, 1 low relevance, 1 not assessed."
    assert [r.reference.reference_id for r in flagged] == ["R2", "R3"]
