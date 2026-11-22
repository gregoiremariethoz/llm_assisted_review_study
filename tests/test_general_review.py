"""Optional general LLM assessment: separate inputs, failures, source checks, originality."""

from unittest.mock import AsyncMock

from papercheck.models import GeneralLLMFindings
from papercheck.providers.scholarly import ProviderError
from papercheck.services.activity import claim_activity, compact, source_activity
from papercheck.services.general_review import general_review
from papercheck.storage import Store


async def test_general_review_records_model_and_separate_inputs(settings, paper, claim):
    model = type("Model", (), {})()
    model.structured = AsyncMock(
        return_value=GeneralLLMFindings(
            overview="Tentative opinion",
            findings=["Potential issue"],
            suggested_checks=["Repeat benchmark"],
            limitations=[],
        )
    )
    result = await general_review(
        paper, model, Store(settings.data_dir), "general", "gemini", "test-model"
    )
    assert result.status == "complete"
    assert result.provider == "gemini" and result.model_id == "test-model"
    assert "not independently verified" in result.basis
    payload = model.structured.call_args.args[2]
    assert set(payload) == {
        "title",
        "passages",
        "max_claims",
        "originality_cutoff",
        "scholarly_search_results",
    }
    assert "claims" not in payload  # This pass identifies claims independently.
    assert result.finding.limitations


async def test_general_provider_failure_has_no_finding(settings, paper, claim):
    model = type("Model", (), {})()
    model.structured = AsyncMock(side_effect=ProviderError("HTTP 503"))
    result = await general_review(
        paper, model, Store(settings.data_dir), "general", "gemini", "test-model"
    )
    assert result.status == "incomplete" and result.finding is None
    assert "503" in result.error


def test_full_activity_text_and_source_titles(claim):
    text = "A long scientific statement " * 100
    claim.normalized_claim = text.strip()
    assert claim.normalized_claim in claim_activity(claim)
    assert compact(text, 10) == text.strip()
    assert source_activity([text, "Second reference"]) == text + "; Second reference"


async def test_general_review_marks_later_work_ineligible_for_originality(settings, paper, claim, candidate):
    from datetime import date

    from papercheck.text import date_parts

    candidate.publication_date = date_parts([2025, 1, 1], "test")
    candidate.eligibility = "prior"  # Date check must still exclude it.
    model = type("Model", (), {})()
    model.structured = AsyncMock(
        return_value=GeneralLLMFindings(overview="Review", findings=[], suggested_checks=[], limitations=[])
    )
    await general_review(
        paper,
        model,
        Store(settings.data_dir),
        "dates",
        "gemini",
        "model",
        candidates=[candidate],
        cutoff=date(2020, 1, 1),
    )
    row = model.structured.call_args.args[2]["scholarly_search_results"][0]
    assert not row["originality_eligible"]
    assert row["availability"] == "Title and abstract" and row["abstract"]



async def test_general_review_keeps_default_budgets_for_gemini(settings, paper, claim):
    model = type("Model", (), {"provider_name": None})()
    model.structured = AsyncMock(
        return_value=GeneralLLMFindings(overview="Review", findings=[], suggested_checks=[], limitations=[])
    )
    result = await general_review(paper, model, Store(settings.data_dir), "default", "gemini", "model")
    assert any("100,000" in limitation and "abstracts" in limitation for limitation in result.finding.limitations)


async def test_general_review_rejects_fabricated_source(settings, paper, claim):
    from papercheck.models import GeneralClaimFinding

    finding = GeneralClaimFinding(
        claim="Claim",
        scope="Scope",
        assumptions=[],
        possible_falsifier="Test",
        finding="Contradicted",
        evidence="Unsupported",
        source_ids=["invented"],
        paper_pages=[1],
        originality="Unknown",
    )
    model = type("Model", (), {})()
    model.structured = AsyncMock(
        return_value=GeneralLLMFindings(
            overview="Review", claims=[finding], findings=[], suggested_checks=[], limitations=[]
        )
    )
    result = await general_review(
        paper, model, Store(settings.data_dir), "invalid", "gemini", "model"
    )
    assert result.status == "incomplete" and result.finding is None


async def test_general_review_cites_manuscript_and_keeps_valid_findings(settings, paper, claim):
    # Replays the Rivoire2026 failure: the model named the paper itself 'Rivoire et al 2026'.
    from papercheck.models import GeneralClaimFinding
    from papercheck.text import date_parts

    paper.authors = ["Pauline Rivoire", "Michael Lehning"]
    paper.publication_date = date_parts([2026, 3, 14], "test")

    def finding(source_ids):
        return GeneralClaimFinding(
            claim="Claim",
            scope="Scope",
            assumptions=[],
            possible_falsifier="Test",
            finding="No counterevidence found",
            evidence="Manuscript results",
            source_ids=source_ids,
            paper_pages=[1],
            originality="Unknown",
        )

    model = type("Model", (), {})()
    model.structured = AsyncMock(
        return_value=GeneralLLMFindings(
            overview="Review",
            claims=[finding(["manuscript"]), finding(["Rivoire et al 2026"]), finding(["invented"])],
            findings=[],
            suggested_checks=[],
            limitations=[],
        )
    )
    result = await general_review(
        paper, model, Store(settings.data_dir), "manuscript", "gemini", "model"
    )
    assert result.status == "complete"
    assert [c.source_ids for c in result.finding.claims] == [["manuscript"], ["manuscript"]]
    assert any("1 claim finding(s) omitted" in item for item in result.finding.limitations)
    assert result.sources[0]["source_id"] == "manuscript"
    assert '"manuscript"' in model.structured.call_args.args[1]


async def test_general_review_does_not_alias_an_earlier_paper_by_the_same_author(settings, paper, claim):
    from papercheck.services.general_review import names_manuscript
    from papercheck.text import date_parts

    paper.authors = ["Rivoire, Pauline"]
    paper.publication_date = date_parts([2026, 3, 14], "test")
    assert names_manuscript("Rivoire et al. (2026)", paper)
    assert not names_manuscript("Rivoire et al 2025", paper)
    assert not names_manuscript("Lehning 2026", paper)
