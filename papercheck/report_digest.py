"""Short, synthetic views of a saved report, shared by the Streamlit UI (ui.py) and the PDF export.

The full evidence trail stays in the report JSON and audit archive; these helpers pick
what a reviewer needs to read first (verdict order, synopsis, key quotations, flagged references).
"""

import re
from collections import Counter

from .models import Relation

# Most consequential first: a reader should meet contradictions before passes.
VERDICT_ORDER = {
    "Contradicted": 0,
    "Contradicted by established principle": 1,
    "Overstated": 2,
    "Further testing required": 3,
    "No counterevidence found in evidence examined": 4,
}
# Comparison relations that count as overlap with earlier work, strongest first.
OVERLAP = {Relation.SAME: 0, Relation.SUBSTANTIAL: 1, Relation.PARTIAL: 2}


def claim_name(claim_id):
    """Turn an internal id such as "C3" (or "M3") into the display name "Claim 3"."""
    return re.sub(r"^[CM](\d+)$", r"Claim \1", claim_id)


def reference_name(reference_id):
    """Turn a reference id ("R12") into "Reference 12"."""
    return re.sub(r"^R(\d+)$", r"Reference \1", reference_id)


def verdict(assessment):
    """The finding shown for a claim; operational states are named, never scored."""
    review = assessment.falsification
    # No falsification result for this claim (e.g. older reports): show the comparison classification.
    if review is None:
        return assessment.classification.value
    if review.finding:
        return review.finding.verdict.value
    return {
        "incomplete": "Incomplete",
        "requires_clarification": "Requires clarification",
        "non_empirical": "Not empirically testable",
    }.get(review.status, review.status.replace("_", " ").capitalize())


def ordered(assessments):
    """Sort claim assessments by VERDICT_ORDER; unscored states come last."""
    return sorted(assessments, key=lambda a: VERDICT_ORDER.get(verdict(a), 5))


def synopsis(result):
    """One or two sentences: what was assessed and what was found."""
    counts = Counter(verdict(a) for a in result.assessments)
    parts = [f"{n} {label.lower()}" for label, n in sorted(counts.items(), key=lambda i: VERDICT_ORDER.get(i[0], 5))]
    total = len(result.assessments)
    text = f"{total} claim{'s' if total != 1 else ''} assessed" + (": " + "; ".join(parts) + "." if parts else ".")
    inventory = result.claim_inventory
    if inventory and inventory.unassessed:
        n = len(inventory.unassessed)
        text += f" {n} further claim{'s were' if n != 1 else ' was'} identified but not assessed."
    return text


def key_evidence(finding, limit=2):
    """Challenging evidence first, then supporting, at most `limit` quotations."""
    return [*finding.challenging_evidence, *finding.supporting_evidence][:limit]


def closest_work(assessment, candidates, limit=3):
    """Earlier works the comparison judged overlapping, strongest overlap first."""
    rows = sorted(
        (c for c in assessment.comparisons if c.relation in OVERLAP),
        key=lambda c: (OVERLAP[c.relation], -(c.confidence or 0)),
    )
    found = []
    for comparison in rows[:limit]:
        candidate = candidates.get(comparison.candidate_id)
        if candidate:
            found.append(
                f"{candidate.title} ({candidate.year or 'n.d.'}) - {comparison.relation.value.replace('_', ' ')}"
            )
    return found


def reference_digest(references):
    """Counts by relevance band, plus the references that need a reviewer's attention."""
    bands = Counter()
    flagged = []
    for ref in references:
        if ref.score_method == "unassessed":
            bands["not assessed"] += 1
            flagged.append(ref)
        elif ref.relevance_score >= 70:
            bands["high"] += 1
        elif ref.relevance_score >= 40:
            bands["medium"] += 1
        else:
            bands["low"] += 1
            flagged.append(ref)
    order = ("high", "medium", "low", "not assessed")
    summary = f"{len(references)} references: " + ", ".join(
        f"{bands[b]} {b}" + (" relevance" if b != "not assessed" else "") for b in order if bands[b]
    )
    return summary + ".", flagged


def reference_short(ref):
    """One line for a scored reference: name, author and year, score out of 100 and rationale."""
    r = ref.reference
    who = f"{r.author or ''} {r.year or ''}".strip() or r.raw_text[:60]
    score = "not assessed" if ref.score_method == "unassessed" else f"{ref.relevance_score}/100"
    return f"{reference_name(r.reference_id)} ({who}): {score} - {ref.rationale}"


DISCLAIMER = (
    "Decision support for human reviewers. 'No counterevidence found' covers only the evidence examined "
    "and does not establish truth; proposed tests were not executed; relevance scores are uncalibrated. "
    "The full evidence trail is in the report JSON and audit archive."
)
