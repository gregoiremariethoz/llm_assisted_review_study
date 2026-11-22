"""Score saved reports against manually reviewed ground truth (no model or network calls).

Used by `cli.py evaluate` and the scripts under evaluation/. Human review is required before
labels count as ground truth; unreviewed files are reported as not scored.
"""

import json
import math
from pathlib import Path

from rapidfuzz.fuzz import token_set_ratio

from .models import RunReport
from .text import normalize_doi


def _verdict_equivalents(allowed_verdicts):
    """A citation-less contradiction resting on a named established principle is a substantively
    correct match for an answer key still written as plain "Contradicted": the new tier only
    exists because no decisive published citation could be located, not because the underlying
    scientific judgment differs. Older answer keys are not rewritten to add the new label; this
    equivalence is applied at scoring time instead, and flagged separately
    (verdict_established_principle_equivalence) so it stays visible rather than silently accepted.
    """
    allowed = set(allowed_verdicts)
    if "Contradicted" in allowed:
        allowed.add("Contradicted by established principle")
    return allowed


def evaluate_report(ground_truth_path: Path, report_path: Path) -> dict:
    """Score one report: match each annotated claim to an assessed claim (by id, else fuzzy text),
    then compute retrieval recall, nDCG@25, originality class, verdict and demonstration agreement.
    Legacy reports (novelty_v1, no falsification) still load and score where fields exist."""
    truth = json.loads(ground_truth_path.read_text("utf-8"))
    report = RunReport.model_validate_json(report_path.read_text("utf-8"))
    if not truth.get("reviewed", False):
        return {"status": "not_scored", "reason": "Ground truth has not been manually reviewed."}
    if report.run.config.mode == "demo":
        return {"status": "not_scored", "reason": "Synthetic demo runs are not scientific benchmark results."}
    expected_sha = truth.get("paper_sha256")
    if expected_sha and expected_sha != report.paper.sha256:
        raise ValueError("Ground truth belongs to a different manuscript PDF")
    candidates = {c.candidate_id: c for c in report.result.candidates}
    used, results = set(), []
    # Short labels allowed in answer keys -> originality classes (models.Classification).
    aliases = {
        "incremental": "Incremental extension",
        "likely_novel": "Likely novel within searched literature",
        "substantial_overlap": "Substantial overlap with prior work",
        "already_published": "Likely already published",
        "insufficient": "Insufficient evidence to determine",
    }
    annotations = truth.get("claims", [])
    for annotation in annotations:
        available = [a for a in report.result.assessments if a.claim.claim_id not in used]
        exact = next((a for a in available if a.claim.claim_id == annotation.get("claim_id")), None)
        matches = sorted(
            available,
            key=lambda a: token_set_ratio(annotation["claim"], a.claim.normalized_claim),
            reverse=True,
        )
        # Fuzzy matches need a token-set similarity of at least 70; review them before trusting metrics.
        matched = exact or (
            matches[0]
            if matches and token_set_ratio(annotation["claim"], matches[0].claim.normalized_claim) >= 70
            else None
        )
        known = {normalize_doi(d) for d in annotation.get("known_prior_papers", [])} - {None}
        if not matched:
            results.append(
                {
                    "claim": annotation["claim"],
                    "matched_claim": None,
                    "retrieval_recall": 0 if known else None,
                    "recall_at_25": 0 if known else None,
                    "ndcg_at_25": 0 if known else None,
                    "classification_correct": False if annotation.get("expected_novelty") else None,
                    "verdict_correct": False if annotation.get("allowed_verdicts") else None,
                    "verdict_established_principle_equivalence": False,
                    "falsifier_present": False,
                    "demonstration_correct": False if annotation.get("allowed_demonstrations") else None,
                }
            )
            continue
        used.add(matched.claim.claim_id)
        # DOIs retrieved for this claim's own queries (eligible prior work), for retrieval recall.
        pool = {
            c.doi
            for c in report.result.candidates
            if c.eligibility == "prior"
            and any(r.query_id.startswith(matched.claim.claim_id + "_") for r in c.retrievals)
        }
        ranked = [candidates[item.candidate_id].doi for item in matched.comparisons[:25]]
        relevance = [1 if doi in known else 0 for doi in ranked]
        dcg = sum(value / math.log2(i + 2) for i, value in enumerate(relevance))
        ideal = sum(1 / math.log2(i + 2) for i in range(min(len(known), 25)))
        expected = annotation.get("expected_novelty")
        results.append(
            {
                "claim": annotation["claim"],
                "matched_claim": matched.claim.claim_id,
                "retrieval_recall": len(pool & known) / len(known) if known else None,
                "recall_at_25": len(set(ranked) & known) / len(known) if known else None,
                "ndcg_at_25": dcg / ideal if ideal else None,
                "classification_correct": matched.classification.value == aliases.get(expected, expected)
                if expected
                else None,
                "verdict_correct": bool(
                    matched.falsification
                    and matched.falsification.finding
                    and matched.falsification.finding.verdict.value
                    in _verdict_equivalents(annotation["allowed_verdicts"])
                )
                if annotation.get("allowed_verdicts")
                else None,
                "verdict_established_principle_equivalence": bool(
                    matched.falsification
                    and matched.falsification.finding
                    and matched.falsification.finding.verdict.value == "Contradicted by established principle"
                    and "Contradicted by established principle" not in annotation.get("allowed_verdicts", [])
                    and "Contradicted" in annotation.get("allowed_verdicts", [])
                ),
                "falsifier_present": bool(
                    matched.claim.falsification_plan and matched.claim.falsification_plan.falsifier.strip()
                ),
                "assessment_status": matched.falsification.status if matched.falsification else "legacy",
                "demonstration_correct": bool(
                    matched.falsification
                    and matched.falsification.finding
                    and getattr(matched.falsification.finding, "demonstration", None)
                    and matched.falsification.finding.demonstration.judgment
                    in annotation["allowed_demonstrations"]
                )
                if annotation.get("allowed_demonstrations")
                else None,
                "demonstration_status": (
                    "complete"
                    if matched.falsification
                    and matched.falsification.finding
                    and getattr(matched.falsification.finding, "demonstration", None)
                    else "not_recorded"
                ),
            }
        )
    aggregates = {}
    for metric in (
        "retrieval_recall",
        "recall_at_25",
        "ndcg_at_25",
        "classification_correct",
        "verdict_correct",
        "falsifier_present",
        "demonstration_correct",
    ):
        values = [r[metric] for r in results if r[metric] is not None]
        aggregates[metric] = sum(values) / len(values) if values else None
    return {
        "status": "scored",
        "run_id": report.run.run_id,
        "checker": report.result.checker,
        "assessment_status": report.result.assessment_status,
        "model_id": report.result.model_id,
        "prompt_version": report.result.prompt_version,
        "elapsed_seconds": report.run.elapsed_seconds,
        "methods_status": report.result.methods.status if report.result.methods else "not_recorded",
        "methods_observation_count": len(report.result.methods.finding.observations)
        if report.result.methods and report.result.methods.finding
        else 0,
        "claim_match_recall": len(used) / len(annotations) if annotations else None,
        "metrics": aggregates,
        "claims": results,
        "note": "Review fuzzy claim matches before interpreting aggregate metrics.",
    }


def evaluate_claim_identification(inventory, annotations):
    """Score explicitly reviewed matches, never treat fuzzy similarity as scope correctness.

    Expected IDs and manual matches are evaluator-only data. Unmatched extracted claims are
    reported for review, not automatically called hallucinations. No model/provider is invoked.
    """
    if not annotations.get("reviewed"):
        return {"status": "not_scored", "reason": "Identification matches need manual review."}
    expected = set(annotations["expected_ids"])
    actual = {c.claim_id for c in inventory.claims}
    matched_expected, matched_actual, judgments = set(), set(), []
    for row in annotations.get("matches", []):
        ids = set(row["expected_ids"])
        if row["claim_id"] not in actual or not ids <= expected or row["claim_id"] in matched_actual:
            raise ValueError("Unknown or duplicate claim in reviewed identification matches")
        matched_actual.add(row["claim_id"])
        matched_expected.update(ids)
        judgments.append(row)
    flags = annotations.get("flagged_claims", {})
    if not set(flags) <= actual:
        raise ValueError("Unknown extracted claim in identification flags")
    return {
        "status": "scored",
        "expected": len(expected),
        "identified": len(actual),
        "selected_for_assessment": len(inventory.selected_ids),
        "recall": len(matched_expected) / len(expected) if expected else None,
        "omitted_expected_ids": sorted(expected - matched_expected),
        "unmatched_extracted_ids": sorted(actual - matched_actual),
        "scope_errors": sum(row.get("scope_preserved") is False for row in judgments),
        "attribution_errors": sum(row.get("attribution_correct") is False for row in judgments),
        "non_atomic_matches": sum(len(row["expected_ids"]) > 1 for row in judgments),
        "fabricated_assertions": sum("fabricated" in reasons for reasons in flags.values()),
        "duplicate_assertions": sum("duplicate" in reasons for reasons in flags.values()),
        "unreviewed_scope_matches": sum(row.get("scope_preserved") is None for row in judgments),
        "unreviewed_attribution_matches": sum(row.get("attribution_correct") is None for row in judgments),
        "note": "Scores depend on manual matching and scope/attribution review; an unreviewed item is not a pass.",
    }
