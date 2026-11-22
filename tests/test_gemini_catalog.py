"""Gemini free-tier catalogue: works offline; refresh keeps documented models, hides the key."""

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from papercheck.api import create_app
from papercheck.providers.gemini_catalog import FREE_TIER_MODELS, MODELS_URL, GeminiCatalog


@respx.mock
async def test_bundled_catalogue_requires_no_key_or_network():
    result = await GeminiCatalog().get()
    assert [m["id"] for m in result["models"]] == list(FREE_TIER_MODELS)
    assert not result["availability_checked"] and "quota" in result["notice"]
    assert not respx.calls
    with pytest.raises(ValueError, match="Save a Gemini API key"):
        await GeminiCatalog().get(refresh=True)


@respx.mock
async def test_refresh_intersects_documented_free_models_and_hides_key():
    def entry(name, methods=("generateContent",)):
        return {"name": "models/" + name, "supportedGenerationMethods": list(methods)}

    route = respx.get(MODELS_URL).mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "models": [
                        entry("gemini-2.5-flash"),
                        entry("paid-model"),
                        entry("gemini-2.5-pro", ("embedContent",)),
                    ],
                    "nextPageToken": "next",
                },
            ),
            httpx.Response(200, json={"models": [entry("gemini-3.1-flash-lite")]}),
        ]
    )
    catalog = GeminiCatalog()
    result = await catalog.get("test-secret", refresh=True)
    assert {m["id"] for m in result["models"]} == {"gemini-2.5-flash", "gemini-3.1-flash-lite"}
    assert result["availability_checked"] and "test-secret" not in str(result)
    assert route.calls.last.request.url.params["pageToken"] == "next"
    assert route.calls.last.request.headers["x-goog-api-key"] == "test-secret"
    assert "test-secret" not in str(route.calls.last.request.url)
    assert await catalog.get("test-secret") == result and route.call_count == 2
    assert not (await catalog.get("another-key"))["availability_checked"]
    route.mock(return_value=httpx.Response(403, text="test-secret"))
    with pytest.raises(RuntimeError) as error:
        await catalog.get("test-secret", refresh=True)
    assert "test-secret" not in str(error.value)


def test_catalogue_api_available_without_key(settings):
    with TestClient(create_app(settings)) as client:
        result = client.get("/api/providers/gemini/free-models")
        assert result.status_code == 200 and result.json()["models"]
        assert client.get("/api/providers/gemini/free-models?refresh=true").status_code == 409
