"""Study-design review: one call, only located observations kept, repair only if none located."""

from unittest.mock import AsyncMock

from papercheck.models import MethodsConclusion
from papercheck.services.methods import review_methods
from papercheck.storage import Store


def _paper_with_many_method_chunks(paper):
    chunks = [
        paper.chunks[0].model_copy(
            update={
                "chunk_id": f"methods{i}",
                "role": "body",
                "text": (f"Methods detail sentence number {i}. " * 30),
                "location": paper.chunks[0].location.model_copy(update={"section": "Methods", "page": 1}),
            }
        )
        for i in range(200)
    ]
    return paper.model_copy(update={"chunks": chunks})


async def test_review_methods_keeps_default_manuscript_budget_for_gemini(settings, paper):
    big_paper = _paper_with_many_method_chunks(paper)
    model = type("Model", (), {"provider_name": None})()
    model.structured = AsyncMock(
        return_value=MethodsConclusion(observations=[], scope="", missing_materials=[])
    )
    await review_methods(big_paper, model, Store(settings.data_dir), "default-budget")
    payloads = [call.args[2] for call in model.structured.call_args_list]
    assert payloads
    assert any(payload["context_characters"] > 55000 for payload in payloads)
    assert all(payload["context_characters"] <= 110000 for payload in payloads)


def _observation(title, quote):
    from papercheck.models import EvidenceQuote, MethodObservation

    return MethodObservation(
        title=title,
        category="limitation",
        evidence=[EvidenceQuote(source_id="manuscript_methods0", source_text=quote)],
        implication="Matters for the conclusions.",
        countercheck="The authors do not discuss it.",
        suggested_check="Repeat with grouped splits.",
    )


async def test_one_call_keeps_valid_observations_and_withholds_unlocated_ones(settings, paper):
    big_paper = _paper_with_many_method_chunks(paper)
    model = type("Model", (), {})()
    model.structured = AsyncMock(
        return_value=MethodsConclusion(
            observations=[
                _observation("Located", "Methods detail sentence number 0."),
                _observation("Invented", "A sentence that the manuscript never contains anywhere."),
            ],
            scope="Whole manuscript.",
            missing_materials=[],
        )
    )
    result = await review_methods(big_paper, model, Store(settings.data_dir), "one-call")
    # Methods and inference are one call now; a partly valid answer is kept without a repair call.
    assert [call.args[0] for call in model.structured.call_args_list] == ["methods_review"]
    assert result.status == "complete" and [o.title for o in result.finding.observations] == ["Located"]
    assert "1 further observation(s) were withheld" in result.finding.scope


async def test_repair_only_when_no_observation_can_be_located(settings, paper):
    big_paper = _paper_with_many_method_chunks(paper)
    invalid = MethodsConclusion(
        observations=[_observation("Invented", "A sentence that the manuscript never contains anywhere.")],
        scope="Whole manuscript.",
        missing_materials=[],
    )
    model = type("Model", (), {})()
    model.structured = AsyncMock(return_value=invalid)
    result = await review_methods(big_paper, model, Store(settings.data_dir), "repair")
    assert [call.args[0] for call in model.structured.call_args_list] == ["methods_review", "methods_repair"]
    assert result.status == "incomplete" and result.finding is None
