"""Scholarly and AI providers: parsing, audits, structured output, Mistral fallback, rate limits."""

import json
import re
from datetime import date

import httpx
import pytest
import respx

from papercheck.models import ClaimBatch, SearchQuery
from papercheck.providers.gemini_provider import GeminiProvider
from papercheck.providers.scholarly import AuditedHTTP, OpenAlex, from_crossref, unpack_abstract
from papercheck.services.evidence import validate_public_url
from papercheck.storage import Store


def test_abstract_reconstruction_and_publication_dates():
    assert unpack_abstract({"earlier": [1], "An": [0], "method": [2]}) == "An earlier method"
    item = from_crossref(
        {
            "DOI": "10.1234/ABC",
            "title": ["Title"],
            "created": {"date-parts": [[2000, 1, 1]]},
            "published-online": {"date-parts": [[2011, 3]]},
        }
    )
    assert item.doi == "10.1234/abc"
    assert item.publication_date.precision == "month"
    assert str(item.publication_date.latest) == "2011-03-31"


@respx.mock
async def test_crossref_candidates_gain_openalex_abstracts_and_pdf_locations(settings, candidate):
    store = Store(settings.data_dir)
    http = AuditedHTTP(settings, store, "hydrate_test")
    route = respx.get("https://api.openalex.org/works").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W123",
                        "doi": "https://doi.org/" + candidate.doi,
                        "title": candidate.title,
                        "publication_year": 2015,
                        "publication_date": "2015-05-04",
                        "abstract_inverted_index": {"An": [0], "earlier": [1], "method": [2]},
                        "best_oa_location": {"is_oa": True, "pdf_url": "https://example.org/paper.pdf"},
                    }
                ]
            },
        )
    )
    try:
        results = await OpenAlex(http).hydrate([candidate])
        assert results[0].abstract == "An earlier method"
        assert results[0].oa_pdf_urls == ["https://example.org/paper.pdf"]
        assert route.calls.last.request.url.params["filter"].startswith("doi:")
        assert results[0].retrievals[0].provider == "OpenAlex metadata"
    finally:
        await http.close()


@respx.mock
async def test_scholarly_request_filters_and_audit_redacts_keys(settings):
    settings.openalex_api_key = "unit-test-key"
    store = Store(settings.data_dir)
    http = AuditedHTTP(settings, store, "test_run")
    route = respx.get("https://api.openalex.org/works").mock(
        return_value=httpx.Response(200, json={"results": []})
    )
    query = SearchQuery(query_id="C1_Q1", claim_id="C1", text="test concept", strategy="test")
    try:
        assert await OpenAlex(http).search(query, date(2010, 1, 1)) == []
        assert "to_publication_date:2009-12-31" in route.calls.last.request.url.params["filter"]
        assert route.calls.last.request.headers["Authorization"] == "Bearer unit-test-key"
        await OpenAlex(http).search(query, date(2010, 1, 1))
        assert route.call_count == 1
        assert "unit-test-key" not in "".join(
            p.read_text("utf-8") for p in store.run_dir("test_run").glob("*.json")
        )
    finally:
        await http.close()


@respx.mock
async def test_gemini_structured_output_and_cache(settings):
    settings.gemini_api_key = "unit-test-gemini"
    store = Store(settings.data_dir)
    route = respx.post(re.compile(r"https://generativelanguage.googleapis.com/.*:generateContent")).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": '{"claims": []}'}]},
                        "finishReason": "STOP",
                    }
                ],
                "modelVersion": settings.gemini_model,
                "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 5, "totalTokenCount": 25},
            },
        )
    )
    provider = GeminiProvider(settings, store, "test_gemini")
    try:
        result = await provider.structured("test", "Extract", {"text": "no claim"}, ClaimBatch)
        assert result.claims == []
        await provider.structured("test", "Extract", {"text": "no claim"}, ClaimBatch)
        assert route.call_count == 1
        from papercheck.providers.images import PageImage

        image = PageImage("image1", "document1", 3, b"first image")
        await provider.structured("test", "Extract", {"text": "no claim"}, ClaimBatch, images=[image])
        assert route.call_count == 2
        await provider.structured("test", "Extract", {"text": "no claim"}, ClaimBatch, images=[image])
        assert route.call_count == 2
        changed = PageImage("image1", "document1", 3, b"changed image")
        await provider.structured("test", "Extract", {"text": "no claim"}, ClaimBatch, images=[changed])
        assert route.call_count == 3
        payload = json.loads(route.calls.last.request.content)
        assert payload["generationConfig"]["responseMimeType"] == "application/json"
        assert payload["contents"][0]["parts"][-1]["inlineData"]["mimeType"] == "image/png"
        audits = "".join(p.read_text("utf-8") for p in store.run_dir("test_gemini").glob("*.json"))
        assert "sha256" in audits and changed.encoded() not in audits
        assert "unit-test-gemini" not in "".join(
            p.read_text("utf-8") for p in store.run_dir("test_gemini").glob("*.json")
        )
    finally:
        await provider.close()


async def test_gemini_honors_free_tier_retry_delay(settings, monkeypatch):
    from unittest.mock import AsyncMock

    from google.genai import errors

    settings.gemini_api_key = "unit-test-gemini"
    provider = GeminiProvider(settings, Store(settings.data_dir), "retry_test")
    error = errors.APIError(
        429,
        {
            "error": {
                "message": "Quota exceeded. Please retry in 25.4s.",
                "details": [{"retryDelay": "25.4s"}],
            }
        },
    )
    operation = AsyncMock(side_effect=[error, "success"])
    sleep = AsyncMock()
    monkeypatch.setattr("papercheck.providers.gemini_provider.asyncio.sleep", sleep)
    try:
        assert await provider._retry(operation) == "success"
        assert sleep.call_args.args[0] == pytest.approx(26.4)
    finally:
        await provider.close()


@pytest.mark.parametrize(
    "url",
    ["file:///etc/passwd", "http://127.0.0.1/paper.pdf", "http://[::1]/x", "https://user:pass@example.org/x"],
)
async def test_fulltext_rejects_local_or_authenticated_urls(url):
    from papercheck.providers.scholarly import ProviderError

    with pytest.raises(ProviderError):
        await validate_public_url(url)


@respx.mock
@pytest.mark.parametrize("compatible", [False, True])
async def test_openai_and_compatible_structured_contract(settings, compatible):
    from papercheck.providers.openai_provider import OpenAIProvider

    settings.openai_api_key = "unit-openai-key"
    settings.compatible_base_url = "http://localhost:11434/v1"
    settings.compatible_model = "local-test"
    if compatible:
        route = respx.post("http://localhost:11434/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "chat-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "local-test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": '{"claims":[]}'},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )
        )
    else:
        route = respx.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "resp-test",
                    "object": "response",
                    "created_at": 0,
                    "status": "completed",
                    "model": settings.llm_model,
                    "output": [
                        {
                            "id": "msg-test",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": '{"claims":[]}', "annotations": []}],
                        }
                    ],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "total_tokens": 15,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens_details": {"reasoning_tokens": 0},
                    },
                },
            )
        )
    provider = OpenAIProvider(settings, Store(settings.data_dir), "openai_test", compatible=compatible)
    try:
        result = await provider.structured("test", "Extract", {"text": "no claim"}, ClaimBatch)
        assert result.claims == []
        assert route.call_count == 1
    finally:
        await provider.close()


def _completion(content):
    import httpx

    return httpx.Response(
        200,
        json={
            "id": "test",
            "object": "chat.completion",
            "created": 0,
            "model": "mistral-small-latest",
            "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
            ],
        },
    )


async def test_mistral_receives_strict_schema_and_falls_back_when_rejected(settings):
    import json

    import httpx
    import respx

    from papercheck.models import ClaimBatch
    from papercheck.providers.factory import create_model
    from papercheck.storage import Store

    settings.extra_providers["mistral"] = {"api_key": "mistral-test-key", "model": "mistral-small-latest"}
    with respx.mock:
        route = respx.post("https://api.mistral.ai/v1/chat/completions").mock(
            side_effect=[
                _completion('{"claims":[]}'),
                httpx.Response(400, json={"message": "Invalid json_schema"}),
                _completion('{"claims":[]}'),
                _completion('{"claims":[]}'),
            ]
        )
        model = create_model(settings, Store(settings.data_dir), "schema", "live", "mistral")
        try:
            await model.structured("first_call", "Test", {"n": 1}, ClaimBatch)
            first = json.loads(route.calls[0].request.content)["response_format"]
            assert first["type"] == "json_schema" and first["json_schema"]["strict"] is True
            assert first["json_schema"]["name"] == "first_call"
            assert "properties" in first["json_schema"]["schema"]
            # A rejected schema retries once in JSON object mode, then stays there for the run.
            await model.structured("second_call", "Test", {"n": 2}, ClaimBatch)
            assert json.loads(route.calls[1].request.content)["response_format"]["type"] == "json_schema"
            assert json.loads(route.calls[2].request.content)["response_format"] == {"type": "json_object"}
            await model.structured("third_call", "Test", {"n": 3}, ClaimBatch)
            assert json.loads(route.calls[3].request.content)["response_format"] == {"type": "json_object"}
            assert route.call_count == 4
        finally:
            await model.close()


def test_default_models_are_current(settings):
    from papercheck.settings import PROVIDER_PRESETS

    assert settings.llm_model == "gpt-5.6-luna"
    assert settings.anthropic_model == "claude-haiku-4-5"
    assert PROVIDER_PRESETS["deepseek"][2] == "deepseek-flash"


async def test_per_minute_rate_limit_waits_and_retries_instead_of_failing(settings):
    import httpx
    import respx

    from papercheck.models import ClaimBatch
    from papercheck.providers.factory import create_model
    from papercheck.storage import Store

    settings.extra_providers["mistral"] = {"api_key": "mistral-test-key", "model": "mistral-small-latest"}
    limited = httpx.Response(429, json={"message": "Rate limit exceeded"}, headers={"retry-after": "0"})
    with respx.mock:
        # The client library retries twice itself; PaperChecker then waits and tries again.
        route = respx.post("https://api.mistral.ai/v1/chat/completions").mock(
            side_effect=[limited, limited, limited, _completion('{"claims":[]}')]
        )
        model = create_model(settings, Store(settings.data_dir), "rate", "live", "mistral")
        model.model.rate_limit_wait = 0
        try:
            assert (await model.structured("rate_test", "Test", {}, ClaimBatch)).claims == []
            assert route.call_count == 4
        finally:
            await model.close()


def test_reasoning_model_replies_keep_only_the_answer_blocks():
    # Mistral Large 4 returns [thinking, text] blocks; only the text block is the JSON answer.
    from papercheck.providers.openai_provider import reply_text

    blocks = [
        {"type": "thinking", "thinking": [{"type": "text", "text": "Let me reason {not json"}]},
        {"type": "text", "text": '{"claims": []}'},
    ]
    assert json.loads(reply_text(blocks)) == {"claims": []}
    assert reply_text('{"claims": []}') == '{"claims": []}' and reply_text(None) == ""
