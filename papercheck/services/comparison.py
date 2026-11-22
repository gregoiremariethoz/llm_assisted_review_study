"""Originality check: compare a claim with earlier candidate works and classify its novelty.

Called per claim by pipeline.py: compare_candidates makes the model calls (task 'compare'), and
assess_claim turns the validated comparisons into a deterministic classification.
"""

from ..models import (
    Claim,
    ClaimAssessment,
    Classification,
    Comparison,
    ComparisonBatch,
    Coverage,
    EvidenceSource,
    Relation,
)
from ..providers.scholarly import ProviderError
from ..text import normalize
from .activity import claim_activity, source_activity
from .evidence import model_source

COMPARE_PROMPT = """For each candidate, does the supplied earlier text contain this manuscript's claimed
contribution fully or partly? Assess object/method, task, data, domain and scope separately.
Relations: same means the complete claimed contribution is explicitly present; substantial_overlap means
the central contribution is already present; partial_overlap means only specific components are present;
related_but_distinct means the text explicitly describes a related contribution with a material difference;
unrelated means the supplied text is irrelevant; insufficient_evidence means the supplied text cannot decide.
Every relation except insufficient_evidence needs at least one exact quote from supplied sources.
Title similarity alone is never enough. If there is only an abstract and the claimed detail would require
methods/results, choose insufficient_evidence. State that limitation. A related article's silence about a
component does not prove that component is novel. supported_novelty_types must identify ONLY dimensions
for which the supplied text supports a distinction (method, combination, application, dataset, empirical,
scale, synthesis); otherwise return an empty list. Do not infer a paper-level novelty conclusion.
Set evidence_basis to candidate_contribution, secondary_attribution, or unclear and explain attribution_note.
Identify whose contribution the quoted passage describes. A candidate merely citing another author's work
does not establish that the candidate independently introduced it. Such a passage is secondary_attribution:
trace the cited primary source or earlier public version before making an overlap/priority finding.
In particular, a citation to the target work in an earlier-dated article may expose a version/date issue,
not independent prior art or a lack of originality. Do not turn a reference to the target authors into
another research group's contribution. Secondary attribution alone requires insufficient_evidence.
Return exactly one comparison per supplied candidate_id. Explain specific overlap or uncertainty briefly."""


def insufficient(candidate_id: str, reason: str) -> Comparison:
    """An 'insufficient_evidence' comparison with zero confidence, used for every fallback path."""
    return Comparison(
        candidate_id=candidate_id,
        relation=Relation.INSUFFICIENT,
        overlap_dimensions=[],
        reasoning_summary=reason,
        evidence=[],
        confidence=0,
        supported_novelty_types=[],
        limitations=[reason],
    )


def validate_comparison(
    comparison: Comparison, sources: list[EvidenceSource], require_attribution=False
) -> Comparison:
    """Accept a model comparison only if its evidence is verifiable; otherwise downgrade it to insufficient.

    Every quotation must occur exactly in one of this candidate's own sources (any failure rejects the
    whole comparison). An overlap relation whose evidence describes someone else's work (secondary or
    unclear attribution, or no attribution when required) is withheld as insufficient, keeping its quotes.
    """
    allowed = {s.source_id: s for s in sources if s.candidate_id == comparison.candidate_id}
    verified = []
    for quote in comparison.evidence:
        source = allowed.get(quote.source_id)
        text = normalize(quote.source_text)
        if not source or len(text) < 12 or text not in normalize(source.text):
            return insufficient(
                comparison.candidate_id, "Model evidence failed exact quotation/source validation."
            )
        verified.append(quote.model_copy(update={"source_text": text}))
    if comparison.relation != Relation.INSUFFICIENT and not verified:
        return insufficient(
            comparison.candidate_id, "No verifiable textual evidence accompanied the proposed comparison."
        )
    comparison.evidence = verified
    if comparison.relation in {Relation.SAME, Relation.SUBSTANTIAL, Relation.PARTIAL} and (
        comparison.evidence_basis in {"secondary_attribution", "unclear"}
        or (require_attribution and comparison.evidence_basis is None)
    ):
        withheld = insufficient(
            comparison.candidate_id,
            "Contribution attribution is unresolved; trace the primary source or earlier public version before concluding overlap. "
            + comparison.attribution_note,
        )
        withheld.evidence = verified
        withheld.evidence_basis = comparison.evidence_basis
        withheld.attribution_note = comparison.attribution_note
        return withheld
    if comparison.relation in {Relation.SAME, Relation.SUBSTANTIAL} and len(verified) == 0:
        return insufficient(comparison.candidate_id, "No overlap evidence.")
    return comparison


# Passages sent per earlier work. Uncapped, a full-text candidate sent up to nine passages (with
# metadata), which made the comparison the costliest call after falsification.
PASSAGES_PER_CANDIDATE = 4


async def compare_candidates(
    claim: Claim, candidates, sources_by_candidate, model, demo=False, batch_size=8, activity=None
):
    """Compare a claim with candidates in batches of `batch_size` (one model call, task 'compare', each).

    Candidates without evidence sources, missing or duplicated rows, and failed calls all yield
    'insufficient' comparisons. Returns one comparison per candidate, in the input order.
    """
    output = []
    if demo:
        return [
            insufficient(c.candidate_id, "Offline demo fixture: no scientific judgment was performed.")
            for c in candidates
        ]
    for offset in range(0, len(candidates), batch_size):
        batch = candidates[offset : offset + batch_size]
        ready = [c for c in batch if sources_by_candidate.get(c.candidate_id)]
        output.extend(
            insufficient(c.candidate_id, "No abstract or usable full text was available.")
            for c in batch
            if c not in ready
        )
        if not ready:
            continue
        payload = {
            "claim": claim.model_dump(mode="json"),
            "candidates": [
                {
                    "candidate_id": c.candidate_id,
                    "title": c.title,
                    "date": c.publication_date.model_dump(mode="json"),
                    # The best-ranked passages only, without metadata the model does not use; quotations
                    # are still validated against all of the candidate's passages.
                    "sources": [
                        model_source(s) for s in sources_by_candidate[c.candidate_id][:PASSAGES_PER_CANDIDATE]
                    ],
                }
                for c in ready
            ],
        }
        if activity:
            activity(
                f"Comparing originality of {claim_activity(claim)} against {source_activity(c.title for c in ready)}"
            )
        try:
            result = await model.structured("compare", COMPARE_PROMPT, payload, ComparisonBatch)
            by_id = {}
            duplicates = set()
            # A candidate answered twice is ambiguous, so neither answer is used.
            for item in result.comparisons:
                if item.candidate_id in by_id:
                    duplicates.add(item.candidate_id)
                by_id[item.candidate_id] = item
            for candidate in ready:
                item = by_id.get(candidate.candidate_id)
                if item is None or candidate.candidate_id in duplicates:
                    output.append(
                        insufficient(
                            candidate.candidate_id, "Missing or duplicate structured model comparison."
                        )
                    )
                else:
                    output.append(
                        validate_comparison(
                            item, sources_by_candidate[candidate.candidate_id], require_attribution=True
                        )
                    )
        except (ProviderError, ValueError) as exc:
            output.extend(insufficient(c.candidate_id, str(exc)) for c in ready)
    order = {c.candidate_id: index for index, c in enumerate(candidates)}
    return sorted(output, key=lambda c: order[c.candidate_id])


def assess_claim(
    claim: Claim,
    comparisons: list[Comparison],
    coverage: Coverage,
    candidates: dict,
    sources: dict[str, EvidenceSource],
    demo=False,
) -> ClaimAssessment:
    """Classify a claim's originality from its comparisons with deterministic rules (no model call).

    Only confident (>= 0.75), evidenced comparisons count. Precedence: same contribution in a full text
    with a verified date -> already published; same/substantial -> overlap; partial -> incremental;
    'likely novel' only with distinct work and adequate search coverage; otherwise insufficient.
    """
    strong = [c for c in comparisons if c.confidence >= 0.75 and c.evidence]
    same = [c for c in strong if c.relation == Relation.SAME]
    substantial = [c for c in strong if c.relation == Relation.SUBSTANTIAL]
    partial = [c for c in strong if c.relation == Relation.PARTIAL and c.supported_novelty_types]
    distinct = [c for c in strong if c.relation == Relation.DISTINCT and c.supported_novelty_types]
    fulltext_same = [
        c
        for c in same
        if any(
            sources[e.source_id].kind == "full_text" and sources[e.source_id].date_status == "verified"
            for e in c.evidence
        )
    ]
    # "Likely novel" asserts an absence, so it requires broad, complete search coverage: all queries
    # succeeded, many eligible candidates with evidence, and no undecided comparison among the top five.
    adequate = (
        coverage.queries_succeeded >= 4
        and coverage.queries_succeeded == coverage.queries_attempted
        and coverage.eligible_candidates >= 20
        and coverage.candidates_with_evidence >= 15
        and len(strong) >= 15
        and not any(c.relation == Relation.INSUFFICIENT for c in comparisons[:5])
    )
    selected = []
    classification = Classification.INSUFFICIENT
    summary = "The retrieved and verified evidence is insufficient to determine the novelty of this claim."
    if demo:
        summary = "Demonstration only. Keyword extraction and synthetic candidates do not establish novelty or overlap."
    elif fulltext_same:
        classification, selected = Classification.PUBLISHED, fulltext_same
    elif same or substantial:
        classification, selected = Classification.OVERLAP, same or substantial
    elif partial:
        classification, selected = Classification.INCREMENTAL, partial
    elif (
        adequate
        and distinct
        and not any(
            c.relation in {Relation.SAME, Relation.SUBSTANTIAL, Relation.PARTIAL} for c in comparisons
        )
    ):
        classification, selected = Classification.LIKELY_NOVEL, distinct
    if selected:
        summary = selected[0].reasoning_summary
        if classification == Classification.LIKELY_NOVEL:
            summary += " This applies only to the searched literature; absence of earlier work has not been established."
    if classification == Classification.INSUFFICIENT and not demo:
        summary += f" Compared {len(comparisons)} candidates; {coverage.candidates_with_evidence} had accessible evidence."
    # Confidence is capped at 0.9, and at 0.7 for "likely novel" (absence of evidence is weaker).
    confidence = min(0.9, max((c.confidence for c in selected), default=0))
    if classification == Classification.LIKELY_NOVEL:
        confidence = min(confidence, 0.7)
    supported = list(dict.fromkeys(t for c in selected for t in c.supported_novelty_types))
    # Strongly overlapping earlier work that the manuscript's bibliography does not cite.
    uncited = (
        [
            c.candidate_id
            for c in strong
            if c.relation in {Relation.SAME, Relation.SUBSTANTIAL}
            and candidates[c.candidate_id].citation_status == "not_found"
        ]
        if not demo
        else []
    )
    return ClaimAssessment(
        claim=claim,
        classification=classification,
        confidence=confidence,
        summary=summary,
        supported_novelty_types=supported,
        closest_prior_work=[c.candidate_id for c in comparisons[:5]],
        comparisons=comparisons,
        coverage=coverage,
        uncited_prior_work=uncited,
    )
