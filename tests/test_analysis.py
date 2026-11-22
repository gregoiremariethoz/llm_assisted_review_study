"""Earlier-work comparison: verified quotes, strict cutoff, no own versions, no results is not novelty."""

from datetime import date

import pytest

from papercheck.models import (
    ClaimBatch,
    ClaimDraft,
    Classification,
    Comparison,
    Coverage,
    EvidenceQuote,
    EvidenceSource,
    FalsificationPlan,
    Relation,
)
from papercheck.providers.demo import DemoModel
from papercheck.services.claim_inventory import extract_inventory
from papercheck.services.claims import generate_queries
from papercheck.services.comparison import assess_claim, validate_comparison
from papercheck.services.ranking import assess_eligibility, match_citation, merge_candidates, rank_candidates
from papercheck.text import date_parts


async def selected_claims(paper, model, limit, demo=False):
    """The claims selected for assessment and the inventory warnings (as the pipeline uses them)."""
    inventory = await extract_inventory(paper, model, limit, demo=demo, debug=limit == 1)
    return [c for c in inventory.claims if c.claim_id in inventory.selected_ids], inventory.warnings



async def test_exact_quote_relocation_and_invented_threshold_is_flagged(paper, claim):
    chunk = next(c for c in paper.chunks if c.role == "body" and len(c.text) > 30)
    draft = ClaimDraft(**claim.model_dump(exclude={"claim_id", "location", "manuscript_label"}))
    draft.chunk_id = "incorrect_block"
    draft.verbatim_text = chunk.text
    draft.falsification_plan = FalsificationPlan(
        testability="testable",
        statement=draft.normalized_claim,
        scope=["Quoted setting"],
        assumptions=["Matched conditions"],
        falsifier="A runtime increase of 9876 percent.",
    )
    calls = []

    class Model:
        async def structured(self, task, prompt, payload, schema):
            calls.append(task)
            return ClaimBatch(claims=[draft.model_copy(deep=True)])

    claims, warnings = await selected_claims(paper, Model(), 10)
    # One extraction call: the quotation is relocated locally, and the invented threshold is reported
    # on the claim (it would be assessed as Incomplete) rather than repaired by a second call.
    assert calls == ["extract_claims"]
    assert len(claims) == 1 and claims[0].chunk_id == chunk.chunk_id
    assert any("unique exact quotation" in w for w in warnings)
    assert claims[0].falsification_error and "9876" in claims[0].falsification_plan.falsifier



async def test_a_number_stated_elsewhere_in_the_manuscript_is_not_an_invented_threshold(paper, claim):
    chunk = next(c for c in paper.chunks if c.role == "body" and len(c.text) > 30)
    # A number the manuscript states in another passage than the claim's own quotation.
    number = "137"
    assert number not in chunk.text
    paper.chunks.append(
        chunk.model_copy(update={"chunk_id": "p009_b099", "text": f"We analysed {number} catchments."})
    )
    draft = ClaimDraft(**claim.model_dump(exclude={"claim_id", "location", "manuscript_label"}))
    draft.chunk_id, draft.verbatim_text = chunk.chunk_id, chunk.text
    draft.context_passages = []
    draft.falsification_plan = FalsificationPlan(
        testability="testable",
        statement=draft.normalized_claim,
        scope=["Quoted setting"],
        assumptions=["Matched conditions"],
        falsifier=f"A result differing from the {number} reported cases.",
    )

    class Model:
        async def structured(self, task, prompt, payload, schema):
            return ClaimBatch(claims=[draft.model_copy(deep=True)])

    claims, _ = await selected_claims(paper, Model(), 10)
    assert claims and claims[0].falsification_error is None

def comparison(
    relation=Relation.SAME,
    text="We introduce conditional image simulation using patch quilting for geological structures.",
):
    return Comparison(
        candidate_id="P1",
        relation=relation,
        overlap_dimensions=["method", "task"],
        reasoning_summary="Earlier text describes the claimed approach.",
        evidence=[EvidenceQuote(source_id="S1", source_text=text)],
        confidence=0.9,
        supported_novelty_types=[],
        limitations=[],
    )


def source(candidate):
    return EvidenceSource(
        source_id="S1", candidate_id="P1", kind="abstract", text=candidate.abstract, url=candidate.url
    )


def test_hallucinated_or_foreign_quotations_cannot_support_overlap(candidate):
    valid = source(candidate)
    assert validate_comparison(comparison(), [valid]).relation == Relation.SAME
    assert (
        validate_comparison(comparison(text="A statement absent from the retrieved paper."), [valid]).relation
        == Relation.INSUFFICIENT
    )
    foreign = valid.model_copy(update={"candidate_id": "P2"})
    assert validate_comparison(comparison(), [foreign]).relation == Relation.INSUFFICIENT


def test_no_results_never_means_novel(claim):
    result = assess_claim(claim, [], Coverage(queries_attempted=6, queries_succeeded=6), {}, {})
    assert result.classification == Classification.INSUFFICIENT
    assert result.confidence == 0


def test_secondary_attribution_does_not_establish_independent_prior_art(candidate):
    text = "Smith et al. [2010] introduced the list-based method described here."
    evidence = source(candidate).model_copy(update={"text": text})
    proposed = comparison(Relation.SUBSTANTIAL, text)
    proposed.evidence_basis = "secondary_attribution"
    proposed.attribution_note = "This passage attributes the contribution to a different source."
    checked = validate_comparison(proposed, [evidence], require_attribution=True)
    assert checked.relation == Relation.INSUFFICIENT
    assert checked.evidence and checked.attribution_note
    proposed.evidence_basis = None
    assert (
        validate_comparison(proposed, [evidence], require_attribution=True).relation == Relation.INSUFFICIENT
    )
    proposed.evidence_basis = "candidate_contribution"
    assert (
        validate_comparison(proposed, [evidence], require_attribution=True).relation == Relation.SUBSTANTIAL
    )


def test_fast_novelty_is_reachable_without_embeddings_but_still_requires_coverage(settings, claim, candidate):
    assert settings.for_run("fast").compare_top_k >= 15
    candidates, comparisons = {}, []
    for i in range(15):
        cid = f"P{i}"
        candidates[cid] = candidate.model_copy(update={"candidate_id": cid})
        comparisons.append(
            comparison(Relation.DISTINCT).model_copy(
                update={"candidate_id": cid, "supported_novelty_types": ["method"]}
            )
        )
    coverage = Coverage(
        queries_attempted=6,
        queries_succeeded=6,
        eligible_candidates=25,
        candidates_with_evidence=15,
        candidates_compared=15,
        embedding_available=False,
    )
    result = assess_claim(claim, comparisons, coverage, candidates, {})
    assert result.classification == Classification.LIKELY_NOVEL
    coverage.queries_succeeded = 5
    assert (
        assess_claim(claim, comparisons, coverage, candidates, {}).classification
        == Classification.INSUFFICIENT
    )


def test_same_abstract_cannot_assert_already_published(claim, candidate):
    result = assess_claim(claim, [comparison()], Coverage(), {"P1": candidate}, {"S1": source(candidate)})
    assert result.classification == Classification.OVERLAP
    fulltext = source(candidate).model_copy(update={"kind": "full_text", "date_status": "verified"})
    result = assess_claim(claim, [comparison()], Coverage(), {"P1": candidate}, {"S1": fulltext})
    assert result.classification == Classification.PUBLISHED


def test_missing_references_do_not_create_uncited_warning(paper, candidate, claim):
    paper.references_complete = False
    paper.references = []
    match_citation(candidate, paper)
    result = assess_claim(claim, [comparison()], Coverage(), {"P1": candidate}, {"S1": source(candidate)})
    assert candidate.citation_status == "unknown"
    assert result.uncited_prior_work == []


@pytest.mark.parametrize(
    "parts,cutoff,expected",
    [
        ([2015], date(2015, 6, 1), "uncertain"),
        ([2015], date(2016, 1, 1), "prior"),
        ([2015, 6, 1], date(2015, 6, 1), "excluded"),
        ([2016, 1, 1], date(2015, 6, 1), "excluded"),
    ],
)
def test_strict_cutoff_and_date_precision(paper, candidate, parts, cutoff, expected):
    candidate.publication_date = date_parts(parts, "test")
    assess_eligibility(candidate, paper, cutoff)
    assert candidate.eligibility == expected


def test_self_and_linked_versions_are_excluded(paper, candidate):
    paper.doi = "10.1234/manuscript"
    paper.related_version_ids = [candidate.doi]
    assess_eligibility(candidate, paper, date(2020, 1, 1))
    assert candidate.eligibility == "excluded"


def test_dedup_preserves_provenance(candidate):
    from papercheck.models import Retrieval, utcnow

    first = candidate.model_copy(deep=True)
    second = candidate.model_copy(deep=True)
    first.retrievals = [
        Retrieval(query_id="C1_Q1", query="first", provider="OpenAlex", retrieved_at=utcnow())
    ]
    second.retrievals = [
        Retrieval(query_id="C1_Q2", query="second", provider="Crossref", retrieved_at=utcnow())
    ]
    merged = merge_candidates([first, second])
    assert len(merged) == 1
    assert {r.provider for r in merged[0].retrievals} == {"OpenAlex", "Crossref"}


async def test_relevance_dominates_citation_count(claim, candidate):
    irrelevant = candidate.model_copy(
        update={
            "candidate_id": "P2",
            "title": "Medieval pottery decoration",
            "abstract": "A catalog of decorative pots and ceramics.",
            "citation_count": 1000000,
        }
    )
    ranked, _ = await rank_candidates(claim, [irrelevant, candidate], DemoModel(), 25)
    assert ranked[0].candidate_id == candidate.candidate_id
    assert len(generate_queries(claim)) >= 4


async def test_invented_manuscript_quote_rejected(paper, claim):
    class BadModel:
        async def structured(self, *args):
            values = claim.model_dump(exclude={"claim_id", "location", "manuscript_label"})
            values["chunk_id"] = paper.chunks[0].chunk_id
            return ClaimBatch(claims=[ClaimDraft(**values)])

    claims, warnings = await selected_claims(paper, BadModel(), 10)
    assert not claims
    assert any("rejected" in w for w in warnings)


async def test_comparison_sends_at_most_four_compact_passages_per_candidate(claim, candidate):
    from papercheck.models import ComparisonBatch
    from papercheck.services.comparison import PASSAGES_PER_CANDIDATE, compare_candidates

    passages = [
        EvidenceSource(source_id=f"S{i}", candidate_id="P1", kind="full_text", text=f"Passage {i} " * 40,
                       url=candidate.url)
        for i in range(9)
    ]
    seen = []

    class Model:
        async def structured(self, task, prompt, payload, schema):
            seen.append(payload)
            return ComparisonBatch(comparisons=[])

    await compare_candidates(claim, [candidate], {"P1": passages}, Model())
    sent = seen[0]["candidates"][0]["sources"]
    assert len(sent) == PASSAGES_PER_CANDIDATE and [s["source_id"] for s in sent] == ["S0", "S1", "S2", "S3"]
    assert set(sent[0]) == {"source_id", "kind", "text"}  # no url, ids or version metadata
