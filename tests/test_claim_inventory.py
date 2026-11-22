"""Offline identification benchmarks: scoped, unnumbered prose rather than answer-key claims."""

import io
from unittest.mock import AsyncMock

import pytest
from pypdf import PdfReader

from papercheck.models import (
    ClaimBatch,
    ClaimDraft,
    ClaimPassage,
    FalsificationPlan,
    Location,
    TextChunk,
)
from papercheck.services.claim_inventory import deduplicate, excerpts, extract_inventory
from papercheck.services.review import claim_passages
from papercheck.storage import Store


def manuscript(paper, paragraphs):
    chunks = [
        TextChunk(
            chunk_id=f"p{i}",
            text=text,
            raw_text=text,
            location=Location(page=i, section=section, paragraph_id=f"p{i}", bbox=(0, 0, 100, 100)),
        )
        for i, (section, text) in enumerate(paragraphs, 1)
    ]
    return paper.model_copy(deep=True, update={"chunks": chunks, "title": "Scoped benchmark"})


def draft(claim, chunk, statement=None, **updates):
    data = claim.model_dump(exclude={"claim_id", "location", "manuscript_label"})
    data.update(
        chunk_id=chunk.chunk_id,
        verbatim_text=chunk.text,
        normalized_claim=statement or chunk.text,
        assertion_kind="empirical",
        falsification_plan=FalsificationPlan(
            testability="testable",
            statement=statement or chunk.text,
            scope=["Stated benchmark conditions"],
            assumptions=["Reported measurements"],
            falsifier="A reproducible result inconsistent with the stated comparison under the same conditions.",
        ),
        context_passages=[ClaimPassage(role="scope", chunk_id=chunk.chunk_id, verbatim_text=chunk.text)],
    )
    data.update(updates)
    return ClaimDraft.model_validate(data)


class Model:
    def __init__(self, claims):
        self.claims, self.calls = claims, []

    async def structured(self, task, prompt, payload, schema):
        self.calls.append((task, payload))
        if task == "extract_claims":
            return ClaimBatch(claims=[c.model_copy(deep=True) for c in self.claims])
        raise AssertionError(f"Claim identification makes one extraction call, not {task}")


async def test_inventory_is_independent_of_assessment_budget_and_round_robins_groups(paper, claim):
    paper = manuscript(paper, [("Results", f"Our method reduces error on benchmark {i}.") for i in range(5)])
    claims = [
        draft(claim, c, contribution_group="Accuracy" if i < 3 else "Efficiency")
        for i, c in enumerate(paper.chunks)
    ]
    model = Model(claims)
    inventory = await extract_inventory(paper, model, 2)
    assert len(inventory.claims) == 5
    assert inventory.selected_ids == ["C1", "C4"]
    assert set(inventory.unassessed) == {"C2", "C3", "C5"}
    assert all("no scientific verdict" in v for v in inventory.unassessed.values())
    assert model.calls[0][1]["max_claims"] == 12
    assert len(model.calls) == 1  # No omission signal, no automatic repeat extraction.


async def test_cited_only_background_and_document_structure_are_excluded(paper, claim):
    paper = manuscript(
        paper,
        [
            ("Introduction", "Smith reported unbiased estimates under these conditions."),
            ("Introduction", "This paper is organized into three sections."),
            ("Results", "We find lower predictive error under independent noise."),
            ("Methods", "We assume independent measurement errors."),
            ("Discussion", "We hypothesize that soil storage causes the observed delay."),
        ],
    )
    claims = [draft(claim, c) for c in paper.chunks]
    claims[0].attribution = "cited_only"
    claims[3].attribution = "adopted_assumption"
    claims[4].attribution = "hypothesis"
    inventory = await extract_inventory(paper, Model(claims), 10)
    assert [c.attribution for c in inventory.claims] == [
        "author_assertion",
        "adopted_assumption",
        "hypothesis",
    ]
    assert len(inventory.claims) == 3


async def test_scope_variants_not_fuzzy_merged_but_exact_repetition_is_linked(paper, claim):
    paper = manuscript(
        paper,
        [
            ("Abstract", "The estimator reduces error for all observed basins under independent noise."),
            ("Results", "The estimator reduces error for some observed basins under independent noise."),
            ("Conclusion", "The estimator reduces error for all observed basins under independent noise."),
        ],
    )
    claims = [draft(claim, c) for c in paper.chunks]
    inventory = await extract_inventory(paper, Model(claims), 10)
    assert len(inventory.claims) == 2
    assert "all observed" in inventory.claims[0].normalized_claim
    assert "some observed" in inventory.claims[1].normalized_claim
    assert any(p.role == "repetition" and p.location.page == 3 for p in inventory.claims[0].context_passages)
    assert len(deduplicate(inventory.claims)) == 2


async def test_numbers_in_located_definition_are_allowed_but_invented_context_is_not(paper, claim):
    paper = manuscript(
        paper,
        [
            ("Results", "Our method is accurate within the stated tolerance."),
            ("Methods", "The tolerance is fifteen percent relative error."),
        ],
    )
    good = draft(
        claim,
        paper.chunks[0],
        context_passages=[
            ClaimPassage(role="definition", chunk_id="wrong", verbatim_text=paper.chunks[1].text)
        ],
    )
    good.falsification_plan.falsifier = "Relative error greater than 15 percent."
    inventory = await extract_inventory(paper, Model([good]), 10)
    assert inventory.claims[0].falsification_error is None
    assert inventory.claims[0].context_passages[0].chunk_id == "p2"
    bad = good.model_copy(deep=True)
    bad.context_passages[0].verbatim_text = "The tolerance is sixteen percent."
    model = Model([bad])
    inventory = await extract_inventory(paper, model, 10)
    assert inventory.audit_status == "not_needed" and len(model.calls) == 1
    assert len(inventory.claims) == 1
    assert inventory.claims[0].context_passages == []  # the invented definition is not kept


async def test_long_block_tail_and_scattered_scope_reach_assessment(paper, claim):
    tail = "Our method reduces error for independently sampled observations."
    text = "Description of measurement equipment. " * 200 + tail
    paper = manuscript(
        paper,
        [
            ("Methods", text),
            ("Limitations", "The comparison excludes extrapolation beyond the training basin."),
        ],
    )
    items, coverage = excerpts(paper)
    assert any(tail in c["text"] for c in items)
    assert coverage["initial_fraction"] == 1
    c = draft(
        claim,
        paper.chunks[0],
        statement=tail,
        verbatim_text=tail,
        context_passages=[
            ClaimPassage(role="qualification", chunk_id="p2", verbatim_text=paper.chunks[1].text)
        ],
    )
    inventory = await extract_inventory(paper, Model([c]), 10)
    passages = claim_passages(paper, inventory.claims[0])
    assert tail in next(p["text"] for p in passages if p["source_id"] == "manuscript_p1")
    assert paper.chunks[1].text in next(p["text"] for p in passages if p["source_id"] == "manuscript_p2")


async def test_cache_reuses_inventory_across_assessment_limits_but_not_model_or_text(paper, claim, tmp_path):
    paper = manuscript(paper, [("Results", f"Our method reduces error in basin {i}.") for i in range(3)])
    model = Model([draft(claim, c) for c in paper.chunks])
    store = Store(tmp_path)
    identity = {"provider": "gemini", "model": "test-model", "thinking": "low"}
    first = await extract_inventory(paper, model, 1, store=store, cache_identity=identity)
    second = await extract_inventory(paper, model, 3, store=store, cache_identity=identity)
    assert len(first.claims) == len(second.claims) == 3
    assert len(model.calls) == 1 and second.cache_hit
    assert len(second.selected_ids) == 3 and not second.unassessed
    await extract_inventory(
        paper, model, 3, store=store, cache_identity={**identity, "model": "another-model"}
    )
    assert len(model.calls) == 2
    paper.chunks[0].text += " Additional conditions."
    await extract_inventory(paper, model, 3, store=store, cache_identity=identity)
    assert len(model.calls) == 3


async def test_cancellation_is_not_converted_to_scientific_result(paper):
    import asyncio

    model = Model([])
    model.structured = AsyncMock(side_effect=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await extract_inventory(paper, model, 10)


async def test_pdf_counts_unassessed_claims_without_listing_them(
    settings, paper, pdf_bytes, claim
):
    from test_history_exports import saved_report

    from papercheck.exports import export_pdf

    store = Store(settings.data_dir)
    report = saved_report(store, paper, pdf_bytes)
    scoped = manuscript(
        paper,
        [
            ("Results", "Our method improves accuracy in Alpine basins."),
            ("Limitations", "Only dense observation networks were evaluated."),
        ],
    )
    claims = [
        draft(
            claim,
            c,
            context_passages=[
                ClaimPassage(role="qualification", chunk_id="p2", verbatim_text=scoped.chunks[1].text)
            ],
        )
        for c in scoped.chunks
    ]
    report.result.claim_inventory = await extract_inventory(scoped, Model(claims), 1)
    store.complete_report(report)
    data = export_pdf(store, [report.run.run_id], False)[0]
    text = "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(data)).pages)
    # The compact report counts unassessed claims instead of listing them.
    assert "1 further claim was identified but not assessed" in text
    assert "Identified but not assessed" not in text


async def test_identification_metrics_count_unassessed_claims_and_disclose_unreviewed_scope(paper, claim):
    from papercheck.evaluation import evaluate_claim_identification

    paper = manuscript(paper, [("Results", f"Our method improves accuracy in basin {i}.") for i in range(3)])
    inventory = await extract_inventory(paper, Model([draft(claim, c) for c in paper.chunks]), 1)
    annotations = {
        "reviewed": True,
        "expected_ids": ["A", "B", "C", "D"],
        "matches": [
            {"claim_id": "C1", "expected_ids": ["A"], "scope_preserved": False, "attribution_correct": True},
            {"claim_id": "C2", "expected_ids": ["B", "C"], "attribution_correct": False},
        ],
        "flagged_claims": {"C3": ["duplicate"]},
    }
    result = evaluate_claim_identification(inventory, annotations)
    assert result["recall"] == 0.75 and result["selected_for_assessment"] == 1
    assert result["omitted_expected_ids"] == ["D"]
    assert result["unmatched_extracted_ids"] == ["C3"]
    assert result["scope_errors"] == result["attribution_errors"] == 1
    assert result["non_atomic_matches"] == result["unreviewed_scope_matches"] == 1
    assert result["fabricated_assertions"] == 0 and result["duplicate_assertions"] == 1
    assert evaluate_claim_identification(inventory, {"reviewed": False})["status"] == "not_scored"


def test_selection_prefers_distinct_quotations(claim):
    from papercheck.models import ClaimInventory
    from papercheck.services.claim_inventory import select_assessments

    def make(claim_id, quote):
        return claim.model_copy(update={"claim_id": claim_id, "verbatim_text": quote, "centrality": "main"})

    # Mistral split each abstract sentence into facets; five slots should cover five sentences.
    claims = [make("C1", "Sentence A."), make("C2", "Sentence A."), make("C3", "Sentence B."),
              make("C4", "Sentence B."), make("C5", "Sentence C."), make("C6", "Sentence D."),
              make("C7", "Sentence E.")]
    picked = select_assessments(ClaimInventory(claims=claims, assessment_limit=5), 5).selected_ids
    assert sorted(picked) == ["C1", "C3", "C5", "C6", "C7"]
    # With too few distinct quotations, facets of the same sentence still fill the budget.
    assert len(select_assessments(ClaimInventory(claims=claims[:4], assessment_limit=3), 3).selected_ids) == 3


async def test_debug_identifies_one_claim_in_one_call(paper, claim):
    paper = manuscript(paper, [("Results", "Our method reduces error and improves runtime.")])
    model = Model([draft(claim, paper.chunks[0])])
    inventory = await extract_inventory(paper, model, 1, debug=True)
    assert inventory.audit_status == "debug" and len(inventory.claims) == 1
    assert [task for task, _ in model.calls] == ["extract_claims"]


def test_selection_prefers_claims_with_a_valid_falsification_plan(claim):
    from papercheck.models import ClaimInventory
    from papercheck.services.claim_inventory import select_assessments

    claims = [
        claim.model_copy(
            update={
                "claim_id": f"C{i}",
                "verbatim_text": f"Sentence {i}.",
                "centrality": "main",
                "falsification_error": "Invented threshold" if i < 3 else None,
            }
        )
        for i in range(1, 6)
    ]
    picked = select_assessments(ClaimInventory(claims=claims, assessment_limit=3), 3).selected_ids
    assert sorted(picked) == ["C3", "C4", "C5"]


def test_quotation_running_into_the_next_chunk_is_located(paper):
    # A paragraph split by a page or figure: the quotation starts in one chunk and ends in the next.
    from papercheck.services.claim_inventory import located, scientific_chunks

    chunks = scientific_chunks(paper)
    first, second = next(
        (a, b) for a, b in zip(chunks, chunks[1:], strict=False) if len(a.text) > 40 and len(b.text) > 40
    )
    quote = first.text[-30:] + " " + second.text[:30]
    found = located(paper, first.chunk_id, quote)
    assert found and found[0].chunk_id == first.chunk_id and not found[3]
    # A typographic near-copy (a missing space) is replaced by the exact manuscript text.
    near = first.text[:60].replace(" ", "", 1)
    found = located(paper, first.chunk_id, near)
    assert found and found[1] in first.text and abs(len(found[1]) - 60) <= 2
