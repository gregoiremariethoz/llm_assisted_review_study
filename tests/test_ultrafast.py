"""Abstract-only fast budgets: kept separate from other depths and the sources slider."""

import io
from datetime import date
from unittest.mock import AsyncMock, Mock

import pytest
from pypdf import PdfReader

from papercheck.exports import export_pdf
from papercheck.models import (
    ClaimBatch,
    ComparisonBatch,
    FalsificationPlan,
    RunConfig,
    RunReport,
    RunState,
)
from papercheck.pipeline import NoveltyChecker
from papercheck.providers.demo import DemoModel
from papercheck.providers.scholarly import ProviderError
from papercheck.services.review import ReferenceScores
from papercheck.storage import Store
from papercheck.text import date_parts


@pytest.mark.parametrize("general", [True, False])
@pytest.mark.parametrize("depth", ["ultrafast", "abstract_only", "debug"])
async def test_ultrafast_extracts_claims_searches_later_work_but_uses_only_abstracts(
    settings, paper, pdf_bytes, candidate, monkeypatch, depth, general
):
    store = Store(settings.data_dir)
    store.save_document(pdf_bytes)
    store.save_paper(paper)
    draft = (await DemoModel().extract(paper, 1)).claims[0]
    draft.falsification_plan = FalsificationPlan(
        statement=draft.normalized_claim,
        scope=["Reported conditions"],
        testability="testable",
        assumptions=["Matching input conditions"],
        falsifier="A reproducible failure under the reported conditions",
    )
    calls = []

    async def structured(task, system, payload, schema, **kwargs):
        calls.append((task, payload))
        assert not kwargs.get("images")
        if task == "extract_claims":
            if task == "extract_claims":
                assert any(c["section"] != "Abstract" for c in payload["chunks"])
            return ClaimBatch(claims=[draft])
        if task == "general_llm_review":
            from papercheck.models import GeneralLLMFindings

            return GeneralLLMFindings(
                overview="General opinion", findings=[], suggested_checks=[], limitations=[]
            )
        if task == "compare":
            assert {c["candidate_id"] for c in payload["candidates"]} == {candidate.candidate_id}
            assert all(s["kind"] == "abstract" for c in payload["candidates"] for s in c["sources"])
            return ComparisonBatch(comparisons=[])
        if task == "falsification":
            assert payload["review_scope"] == "abstracts_only"
            assert all(s["kind"] == "abstract" for s in payload["external_sources"])
            assert "later_abstract" in {s["source_id"] for s in payload["external_sources"]}
            assert any(
                p["source_id"] == "manuscript_" + draft.chunk_id for p in payload["manuscript_passages"]
            )
            assert "tentative_methods_observations" not in payload  # no longer re-sent to every claim
            assert "abstracts-only" in system
            raise ProviderError("Simulated Gemini HTTP 503")
        if task == "reference_relevance":
            assert all(r["source"]["abstract"] for r in payload["references"])
            return ReferenceScores(scores=[])
        raise AssertionError(task)

    model = Mock(
        supports_vision=True,
        structured=structured,
        close=AsyncMock(),
        embed=AsyncMock(side_effect=AssertionError("No embeddings")),
    )
    monkeypatch.setattr("papercheck.pipeline.create_model", lambda *args: model)
    for target in (
        "papercheck.pipeline.local_catalog",
        "papercheck.pipeline.fetch_fulltext",
        "papercheck.pipeline.review_methods",
        "papercheck.services.falsification.prepare_images",
    ):
        monkeypatch.setattr(target, Mock(side_effect=AssertionError("Full-text path must not run")))
    monkeypatch.setattr("papercheck.pipeline.enrich_paper_bounded", AsyncMock())
    later = candidate.model_copy(
        deep=True,
        update={
            "candidate_id": "later",
            "doi": "10.1234/later",
            "title": "Later conditional image simulation benchmarks",
            "publication_date": date_parts([2021, 1, 1], "fixture"),
            "year": 2021,
        },
    )
    no_abstract = candidate.model_copy(
        deep=True,
        update={
            "candidate_id": "missing",
            "doi": "10.1234/missing",
            "title": "Other work with unavailable abstract",
            "abstract": None,
        },
    )
    searches = []

    async def search(self, query, cutoff):
        searches.append((query.purpose, cutoff))
        return [
            candidate.model_copy(deep=True),
            later.model_copy(deep=True),
            no_abstract.model_copy(deep=True),
        ]

    monkeypatch.setattr("papercheck.pipeline.OpenAlex.search", search)
    monkeypatch.setattr("papercheck.pipeline.Crossref.search", search)
    monkeypatch.setattr("papercheck.pipeline.OpenAlex.citing", AsyncMock(return_value=[]))
    monkeypatch.setattr("papercheck.pipeline.OpenAlex.hydrate", AsyncMock(return_value=[]))
    monkeypatch.setattr("papercheck.pipeline.resolve_references", AsyncMock(return_value={}))
    state = RunState(
        run_id="ultrafast",
        config=RunConfig(
            paper_id=paper.paper_id,
            cutoff=date(2020, 1, 1),
            mode="live",
            provider="gemini",
            analysis_depth=depth,
            sources_per_claim=2,
            general_review=general,
        ),
    )
    store.save_run(state)
    result = await NoveltyChecker(settings.for_run(depth, 2), store, state, None).run(paper)
    if depth == "debug":
        assert not {"refine_claims", "conclusion_claims", "audit_claims"} & {t for t, _ in calls}
        assert settings.for_run(depth).max_claims == 1
    external = [s for s in result.general_llm.sources if s["source_id"] != "manuscript"]
    assert len(external) <= 2
    assert len(result.assessments) == 1
    assert result.review_scope == "abstracts_only" and result.methods is None and not result.reviewed_images
    assert all(s.kind == "abstract" for s in result.sources)
    assert {p for p, _ in searches} == {"originality", "validity"}
    assert all(c == date(2020, 1, 1) for p, c in searches if p == "originality")
    assert all(c > date.today() for p, c in searches if p == "validity")
    assert {t for t, _ in calls} >= {"extract_claims", "compare", "falsification"}
    # The independent review is optional: switched off, it makes no call and is not a missing part.
    assert ("general_llm_review" in {t for t, _ in calls}) == general
    assert result.general_llm.status == ("complete" if general else "skipped")
    assert not any("general LLM" in r for r in result.incomplete_reasons)
    a = result.assessments[0]
    assert a.falsification.status == "incomplete" and a.falsification.finding is None
    assert a.coverage.fulltext_documents == 0
    assert result.assessment_status == "incomplete"
    # The report names what is missing instead of a generic warning.
    reasons = " ".join(result.incomplete_reasons)
    assert "Assessment could not complete for Claim 1: Simulated Gemini HTTP 503" in reasons
    assert "could not be assessed for relevance" in reasons
    assert all(r.score_method == "unassessed" for r in result.references)
    assert result.timings["total"] >= 0
    state.status = "completed"
    store.complete_report(RunReport(run=state, paper=paper, result=result))
    content, _, _ = export_pdf(store, [state.run_id], include_publication=True)
    pdf = PdfReader(io.BytesIO(content))
    text = " ".join(p.extract_text() for p in pdf.pages)
    assert (
        ("depth: " + depth.replace("_", " ")) in text
        and "limited to abstracts" in text
        and "INCOMPLETE" in text
        and "Assessment could not complete for Claim 1" in " ".join(text.split())
    )
    assert store.document_path(paper.sha256).read_bytes() == pdf_bytes


def test_ultrafast_budgets_do_not_change_other_modes(settings):
    quick = settings.for_run("ultrafast")
    assert quick.max_claims == settings.max_claims
    assert quick.max_fulltext_pdfs == 0
    assert quick.compare_top_k <= 6 and quick.max_candidates <= 50
    assert settings.for_run("fast").max_fulltext_pdfs > 0
    assert settings.for_run("balanced").max_fulltext_pdfs == settings.max_fulltext_pdfs


@pytest.mark.parametrize("depth", ["ultrafast", "abstract_only", "full_papers", "debug"])
@pytest.mark.parametrize("limit", [1, 6, 30])
def test_source_slider_independent_of_depth(settings, depth, limit):
    run_settings = settings.for_run(depth, limit)
    assert run_settings.compare_top_k == limit
    assert run_settings.max_claims == (1 if depth == "debug" else settings.max_claims)
    # A chosen number of claims applies to every depth except Debug (always one claim).
    assert settings.for_run(depth, limit, 12).max_claims == (1 if depth == "debug" else 12)


def test_auto_sources_start_small_and_fixed_limits_are_kept():
    from papercheck.pipeline import AUTO_MAX_SOURCES, AUTO_SOURCES, initial_sources

    assert initial_sources(None, False) == initial_sources(None, True) == AUTO_SOURCES < AUTO_MAX_SOURCES
    assert [initial_sources(n, False) for n in (1, 6, 30)] == [1, 6, 30]
    assert [initial_sources(n, True) for n in (1, 2, 6)] == [1, 1, 4]
