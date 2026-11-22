"""Controlled evidence validation, distinct from the live-model detection benchmark."""

import json
from pathlib import Path

import pytest
from test_falsification import finding

from papercheck.models import (
    Claim,
    ClaimBatch,
    ClaimDraft,
    Coverage,
    EvidenceQuote,
    EvidenceSource,
)
from papercheck.models import FalsificationVerdict as Verdict
from papercheck.parser import parse_pdf
from papercheck.services.claim_inventory import extract_inventory
from papercheck.services.comparison import assess_claim
from papercheck.services.falsification import review_claims
from papercheck.services.numeric_criteria import unsupported_criteria
from papercheck.storage import Store

FIXTURES = Path(__file__).resolve().parents[1] / "evaluation" / "counterfactual"

async def selected_claims(paper, model, limit, demo=False):
    """The claims selected for assessment and the inventory warnings (as the pipeline uses them)."""
    inventory = await extract_inventory(paper, model, limit, demo=demo, debug=limit == 1)
    return [c for c in inventory.claims if c.claim_id in inventory.selected_ids], inventory.warnings



def inputs():
    pdf = FIXTURES.parents[1] / "Papers_pdf" / "counterfactual.pdf"
    if not pdf.exists() or not FIXTURES.exists():
        pytest.skip("needs the synthetic benchmark (Papers_pdf/counterfactual.pdf and evaluation/counterfactual)")
    paper = parse_pdf(str(pdf))
    claims = [
        Claim.model_validate(c)
        for c in json.loads((FIXTURES / "claims_fixture.json").read_text(encoding="utf-8"))
    ]
    sources = [
        EvidenceSource.model_validate(s)
        for s in json.loads((FIXTURES / "published_evidence.json").read_text(encoding="utf-8"))
    ]
    return paper, claims, sources


async def test_eight_scientific_claims_and_no_organization_target():
    paper, claims, _ = inputs()
    drafts = [
        ClaimDraft.model_validate(c.model_dump(exclude={"claim_id", "location", "manuscript_label"}))
        for c in claims
    ]
    chunk = next(c for c in paper.chunks if "The eight assertions define separate review targets." in c.text)
    meta = drafts[0].model_copy(deep=True)
    meta.chunk_id = chunk.chunk_id
    meta.verbatim_text = "The eight assertions define separate review targets."
    meta.normalized_claim = meta.verbatim_text

    class Model:
        async def structured(self, *args, **kwargs):
            return ClaimBatch(claims=[*drafts, meta])

    extracted, warnings = await selected_claims(paper, Model(), 15)
    assert len(extracted) == 8
    assert {c.manuscript_label for c in extracted} == {f"Claim {i}" for i in range(1, 9)}
    assert not any(c.falsification_error for c in extracted)
    assert not unsupported_criteria("NSE differs from 1", claims[6].verbatim_text)


@pytest.mark.parametrize("passages_available", [True, False])
async def test_published_passages_support_four_challenges_without_false_contradictions(
    tmp_path, passages_available
):
    paper, claims, sources = inputs()
    mapping = {2: "nse_26", 4: "correlation_2", 6: "kriging_7", 8: "errors_22"}
    available = {s.source_id: s for s in sources}
    assessments = [assess_claim(c, [], Coverage(), {}, {}) for c in claims]

    class Model:
        supports_vision = False

        async def structured(self, task, system, payload, schema, **kwargs):
            c = payload["claim"]
            number = int(c["manuscript_label"].split()[-1])
            quote = EvidenceQuote(source_id="manuscript_" + c["chunk_id"], source_text=c["verbatim_text"])
            result = finding(quote)
            if number in mapping:
                result.verdict = Verdict.CONTRADICTED
                sid = mapping[number]
                result.challenging_evidence = (
                    [EvidenceQuote(source_id=sid, source_text=available[sid].text)]
                    if passages_available
                    else [quote]
                )
            return result

    supplied = {c.claim_id: sources if passages_available else [] for c in claims}
    await review_claims(
        paper, assessments, supplied, Model(), Store(tmp_path), "published_fixture", None, "abstract_first"
    )
    contradicted = {
        int(a.claim.manuscript_label.split()[-1])
        for a in assessments
        if a.falsification.finding and a.falsification.finding.verdict == Verdict.CONTRADICTED
    }
    assert contradicted == ({2, 4, 6, 8} if passages_available else set()), [
        (a.claim.claim_id, a.falsification.error) for a in assessments
    ]
    if passages_available:
        assert all(a.falsification.status == "complete" for a in assessments)
    else:
        assert all(a.falsification.finding.verdict == Verdict.FURTHER_TESTING for a in assessments)


async def test_malformed_claim_response_gets_one_repair_and_preserves_other_claims(tmp_path):
    from collections import Counter

    paper, claims, _ = inputs()
    claims = claims[:2]
    assessments = [assess_claim(c, [], Coverage(), {}, {}) for c in claims]
    calls = Counter()

    class Model:
        supports_vision = False

        async def structured(self, task, system, payload, schema, **kwargs):
            c = payload["claim"]
            calls[(c["claim_id"], task)] += 1
            if c["claim_id"] == claims[0].claim_id and task == "falsification":
                raise ValueError("Malformed schema: proposed tests must remain unexecuted")
            return finding(
                EvidenceQuote(source_id="manuscript_" + c["chunk_id"], source_text=c["verbatim_text"])
            )

    await review_claims(paper, assessments, {}, Model(), Store(tmp_path), "malformed", None, "abstract_first")
    assert all(a.falsification.status == "complete" for a in assessments)
    assert calls[(claims[0].claim_id, "falsification_repair")] == 1
    assert calls[(claims[1].claim_id, "falsification_repair")] == 0
    assert any("Malformed" in d for d in assessments[0].falsification.evidence_diagnostics)
