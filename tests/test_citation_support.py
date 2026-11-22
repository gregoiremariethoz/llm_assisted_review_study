"""Cited-reference support check: claim's own citations, abstract-based verdicts, failures."""

from unittest.mock import AsyncMock

from papercheck.models import (
    Candidate,
    CitationContext,
    CitationSupportVerdict,
    EvidenceQuote,
    Location,
    Reference,
)
from papercheck.providers.scholarly import ProviderError
from papercheck.services.citation_support import (
    CitationSupportRow,
    CitationSupportRows,
    claim_citations,
    review_citation_support,
)
from papercheck.storage import Store


def _context(chunk_id, citing_sentence, context_id="R1_use1"):
    return CitationContext(
        context_id=context_id,
        chunk_id=chunk_id,
        location=Location(page=1, section="Results", paragraph_id=chunk_id, bbox=(0, 0, 1, 1)),
        marker="[1]",
        text=citing_sentence,
        match_method="numbered citation",
        citing_sentence=citing_sentence,
    )


def test_claim_citations_matches_only_the_claims_own_chunk_and_sentence(claim):
    claim.chunk_id = "b1"
    claim.verbatim_text = "Patch quilting reduces artifacts in conditional simulation."
    reference = Reference(reference_id="R1", raw_text="Journel, A. (2006). Patch-based methods.", label="1")
    same_chunk_related = _context(
        "b1", "Patch quilting reduces artifacts in conditional simulation, as shown before [1]."
    )
    same_chunk_unrelated = _context(
        "b1", "Unrelated logistics figures are reported elsewhere [1].", context_id="R1_use2"
    )
    other_chunk = _context("b2", "Patch quilting reduces artifacts in conditional simulation [1].", "R1_use3")
    matches = claim_citations(
        claim, [(reference, same_chunk_related), (reference, same_chunk_unrelated), (reference, other_chunk)]
    )
    assert [c.context_id for _, c in matches] == ["R1_use1"]


async def test_claim_with_no_citation_gets_no_citation_verdict_without_a_model_call(settings, paper, claim):
    claim.chunk_id = paper.chunks[0].chunk_id
    model = type("Model", (), {})()
    model.structured = AsyncMock()
    result = await review_citation_support(
        paper, [claim], model, Store(settings.data_dir), "no-citation", {}, demo=False
    )
    assessment = result[claim.claim_id]
    assert assessment.status == "complete"
    assert [f.verdict for f in assessment.findings] == [CitationSupportVerdict.NO_CITATION]
    model.structured.assert_not_called()


async def test_citation_without_a_resolved_abstract_is_unverifiable_without_a_model_call(settings, paper, claim):
    sample = paper.chunks[0]
    anchor = sample.model_copy(
        update={
            "chunk_id": "anchor",
            "role": "body",
            "text": "Patch quilting reduces computation time in this benchmark [1].",
            "location": sample.location.model_copy(update={"section": "Results", "page": 1}),
        }
    )
    paper2 = paper.model_copy(update={"chunks": [anchor], "references": [
        Reference(reference_id="R1", raw_text="Journel, A. (2006). Patch-based methods.", label="1")
    ]})
    claim.chunk_id = "anchor"
    claim.verbatim_text = "Patch quilting reduces computation time in this benchmark."
    model = type("Model", (), {})()
    model.structured = AsyncMock()
    result = await review_citation_support(
        paper2, [claim], model, Store(settings.data_dir), "no-abstract", {}, demo=False
    )
    assessment = result[claim.claim_id]
    assert assessment.status == "complete"
    assert [f.verdict for f in assessment.findings] == [CitationSupportVerdict.UNVERIFIABLE]
    model.structured.assert_not_called()


def _paper_with_one_citation(paper):
    sample = paper.chunks[0]
    anchor = sample.model_copy(
        update={
            "chunk_id": "anchor",
            "role": "body",
            "text": "Patch quilting reduces computation time in this benchmark [1].",
            "location": sample.location.model_copy(update={"section": "Results", "page": 1}),
        }
    )
    reference = Reference(
        reference_id="R1", raw_text="Journel, A. (2006). Patch-based methods.", label="1", title="Patch-based methods"
    )
    paper2 = paper.model_copy(update={"chunks": [anchor], "references": [reference]})
    return paper2, reference


async def test_citation_with_a_resolved_abstract_gets_a_model_verdict(settings, paper, claim):
    paper2, reference = _paper_with_one_citation(paper)
    claim.chunk_id = "anchor"
    claim.verbatim_text = "Patch quilting reduces computation time in this benchmark."
    source = Candidate(
        candidate_id="c1",
        title="Patch-based methods",
        url="https://doi.org/10.1/x",
        doi="10.1/x",
        abstract="Patch-based reconstruction has been shown to reduce runtime on comparable benchmarks.",
    )
    resolved = {"R1": source}
    context_id = "R1_use1"
    model = type("Model", (), {})()
    model.structured = AsyncMock(
        return_value=CitationSupportRows(
            rows=[
                CitationSupportRow(
                    claim_id=claim.claim_id,
                    context_id=context_id,
                    verdict="supported",
                    rationale="The abstract reports the same runtime reduction the claim asserts.",
                    evidence=[
                        EvidenceQuote(
                            source_id=f"{claim.claim_id}::{context_id}",
                            source_text="Patch-based reconstruction has been shown to reduce runtime on comparable benchmarks.",
                        )
                    ],
                )
            ]
        )
    )
    result = await review_citation_support(
        paper2, [claim], model, Store(settings.data_dir), "supported", resolved, demo=False
    )
    assessment = result[claim.claim_id]
    assert assessment.status == "complete"
    assert len(assessment.findings) == 1
    assert assessment.findings[0].verdict == CitationSupportVerdict.SUPPORTED
    assert assessment.findings[0].reference_id == "R1"
    payload = model.structured.call_args.args[2]
    assert payload["items"][0]["source_abstract"] == source.abstract


async def test_invented_quote_is_rejected_and_marked_unverifiable(settings, paper, claim):
    paper2, reference = _paper_with_one_citation(paper)
    claim.chunk_id = "anchor"
    claim.verbatim_text = "Patch quilting reduces computation time in this benchmark."
    source = Candidate(
        candidate_id="c1",
        title="Patch-based methods",
        url="https://doi.org/10.1/x",
        doi="10.1/x",
        abstract="Patch-based reconstruction has been shown to reduce runtime on comparable benchmarks.",
    )
    resolved = {"R1": source}
    model = type("Model", (), {})()
    model.structured = AsyncMock(
        return_value=CitationSupportRows(
            rows=[
                CitationSupportRow(
                    claim_id=claim.claim_id,
                    context_id="R1_use1",
                    verdict="supported",
                    rationale="Fabricated.",
                    evidence=[
                        EvidenceQuote(
                            source_id=f"{claim.claim_id}::R1_use1",
                            source_text="This exact sentence was never written in the abstract.",
                        )
                    ],
                )
            ]
        )
    )
    result = await review_citation_support(
        paper2, [claim], model, Store(settings.data_dir), "invented-quote", resolved, demo=False
    )
    assessment = result[claim.claim_id]
    assert assessment.status == "incomplete"
    assert assessment.findings[0].verdict == CitationSupportVerdict.UNVERIFIABLE


async def test_provider_failure_is_reported_per_claim_not_raised(settings, paper, claim):
    paper2, reference = _paper_with_one_citation(paper)
    claim.chunk_id = "anchor"
    claim.verbatim_text = "Patch quilting reduces computation time in this benchmark."
    source = Candidate(
        candidate_id="c1", title="Patch-based methods", url="https://doi.org/10.1/x", doi="10.1/x",
        abstract="Patch-based reconstruction has been shown to reduce runtime on comparable benchmarks.",
    )
    model = type("Model", (), {})()
    model.structured = AsyncMock(side_effect=ProviderError("HTTP 503"))
    result = await review_citation_support(
        paper2, [claim], model, Store(settings.data_dir), "provider-fail", {"R1": source}, demo=False
    )
    assessment = result[claim.claim_id]
    assert assessment.status == "incomplete"
    assert "503" in assessment.error


async def test_demo_mode_returns_demo_status_for_every_claim(settings, paper, claim):
    model = type("Model", (), {})()
    model.structured = AsyncMock()
    result = await review_citation_support(
        paper, [claim], model, Store(settings.data_dir), "demo", {}, demo=True
    )
    assert result[claim.claim_id].status == "demo"
    model.structured.assert_not_called()
