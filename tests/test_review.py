"""References and providers: splitting, citation contexts, scoring, quota pausing, key redaction."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from papercheck.api import create_app
from papercheck.models import ClaimBatch, Reference, TextChunk
from papercheck.providers.anthropic_provider import AnthropicProvider
from papercheck.providers.factory import create_model
from papercheck.providers.gemini_provider import GeminiProvider
from papercheck.providers.managed import ManagedModel
from papercheck.providers.scholarly import AuditedHTTP, ProviderError, enrich_paper
from papercheck.services.ranking import rank_candidates
from papercheck.services.references import extract_references, locate_citations
from papercheck.services.review import claim_passages, review_references
from papercheck.settings import PROVIDER_PRESETS
from papercheck.storage import Store


def chunk(claim, text, role="body", ident="body1", section="Methods"):
    return TextChunk(
        chunk_id=ident,
        text=text,
        raw_text=text,
        role=role,
        location=claim.location.model_copy(update={"section": section, "paragraph_id": ident}),
    )


def test_split_wrapped_references_preserves_entries_and_provenance(claim):
    chunks = [
        chunk(
            claim,
            "Acknowledgments\nThanks to the reviewers.\nSmith, A. (2010), Simulation of",
            "reference",
            "r1",
        ),
        chunk(
            claim,
            "geological structures. Journal, 12, 20-30.\nJones, B. (2011), Conditional patch simulation.",
            "reference",
            "r2",
        ),
    ]
    refs = extract_references(chunks)
    assert len(refs) == 2
    assert "structures" in refs[0].raw_text
    assert refs[0].chunk_ids == ["r1", "r2"]
    assert refs[0].author == "Smith"
    assert "Acknowledgments" not in refs[0].raw_text


def test_reference_particles_damaged_accents_and_corporate_authors(claim):
    text = "Comunian, A. (2011), A geological model.\nde Marsily, G. (2005), Spatial heterogeneity.\ndell’Arciprete, D. (2012), Hydrofacies simulation.\nG\x02omez-Hern\x02andez, J. (1998), Stochastic hydrogeology.\nLe Ravalec-Dupin, M. (2000), FFT generator.\nPCAST (2010), Designing a digital future."
    refs = extract_references([chunk(claim, text, "reference")])
    assert [r.author for r in refs] == [
        "Comunian",
        "de Marsily",
        "dell’Arciprete",
        "G\x02omez-Hern\x02andez",
        "Le Ravalec-Dupin",
        "PCAST",
    ]
    assert [r.year for r in refs] == [2011, 2005, 2012, 1998, 2000, 2010]


def test_wrapped_author_lists_and_organisational_authors_stay_distinct(claim):
    # Rivoire2026 (IOP style): continuation lines after ',' or 'and' look like new authors.
    text = "\n".join(
        [
            "Dodge Y 2008 Spearman Rank Correlation Coefficient (Springer)",
            "pp 502–5",
            "Federal Office of Meteorology and Climatology MeteoSwiss 2025",
            "Open data documentation (available at: https://",
            "opendatadocs.meteoswiss.ch/) (Accessed 29 August 2025)",
            "Najibi N, Perez A J, Arnold W, Schwarz A, Maendly R and",
            "Steinschneider S 2024 A statewide, weather-regime based",
            "stochastic weather generator Clim. Serv. 34 100485",
            "Pfleiderer P, Jézéquel A, Legrand J, Legrix N, Markantonis I,",
            "Vignotto E and Yiou P 2021 Simulating compound",
            "weather extremes Earth Syst. Dynam. 12 103–20",
        ]
    )
    refs = extract_references([chunk(claim, text, "reference")])
    assert [(r.author, r.year) for r in refs] == [
        ("Dodge", 2008),
        ("MeteoSwiss", 2025),
        ("Najibi", 2024),
        ("Pfleiderer", 2021),
    ]
    body = chunk(claim, "Blocks follow Najibi et al (2024). Station data come from MeteoSwiss (2025).")
    assert locate_citations(refs[2], [body]) and locate_citations(refs[1], [body])


async def test_reference_lookups_finished_within_budget_are_kept(settings):
    from papercheck.services.review import resolve_references

    title = "A fast method for simulating rainfall fields over large domains"
    fast = Reference(reference_id="R1", raw_text=f"Smith J 2010 {title}", author="Smith", year=2010)
    slow = Reference(reference_id="R2", raw_text="Jones K 2012 Slow lookup example", author="Jones", year=2012)

    class HTTP:
        def __init__(self):
            self.settings = settings

        async def get(self, url, params=None, headers=None, *, background=False):
            assert background  # bibliography lookups must not delay literature searches
            if "Slow" in params["query.bibliographic"]:
                await asyncio.sleep(10)
            work = {"DOI": "10.1234/fast", "title": [title], "issued": {"date-parts": [[2010]]},
                    "abstract": "<p>Rainfall simulation.</p>"}
            return {"message": {"items": [work]}}, None

    resolved = await asyncio.wait_for(resolve_references([fast, slow], [], HTTP(), budget=0.2), 2)
    assert resolved["R1"].doi == "10.1234/fast" and resolved["R2"] is None


def test_year_at_entry_end_ignores_doi_digits(claim):
    # Copernicus style: authors wrap, and the year follows the DOI at the end of the entry.
    text = "\n".join(
        [
            "Faranda, D., Alvarez-Castro, C., Messori, G., Rodrigues, D., and",
            "Yiou, P.: The hammam effect or how a warm ocean enhances",
            "large scale atmospheric predictability, Nat. Commun., 10,",
            "1316, https://doi.org/10.1038/s41467-019-09305-8, 2019.",
            "Mavromatis, T. and Hansen, J. W.: Interannual variability, Agr.",
            "Forest Meteorol., 109, 283–296, https://doi.org/10.1016/S0168-1923(01)00272-6, 2001.",
        ]
    )
    refs = extract_references([chunk(claim, text, "reference")])
    assert [(r.author, r.year) for r in refs] == [("Faranda", 2019), ("Mavromatis", 2001)]


def test_citation_sentence_excludes_neighbor_and_second_author(claim):
    text = "We use a baseline described by Journel and Zhang (2006). Our data come from Paola et al. (2001). Computational cost motivates our new method."
    body = chunk(claim, text)
    zhang = Reference(reference_id="R1", raw_text="Zhang et al. (2006)", author="Zhang", year=2006)
    assert not locate_citations(zhang, [body])
    paola = Reference(reference_id="R2", raw_text="Paola (2001)", author="Paola", year=2001)
    found = locate_citations(paola, [body])[0]
    assert found.citing_sentence == "Our data come from Paola et al. (2001)."
    assert "Computational cost" in found.text


def test_claim_evidence_includes_methods_results_and_qualifications(paper, claim):
    claim = claim.model_copy(
        update={
            "normalized_claim": "The simulation is fifty times faster.",
            "verbatim_text": "The simulation is fifty times faster.",
        }
    )
    paper.chunks = [chunk(claim, claim.verbatim_text, ident=claim.chunk_id, section="Abstract")]
    paper.chunks.extend(
        chunk(claim, claim.verbatim_text, ident=f"intro{i}", section="Introduction") for i in range(20)
    )
    paper.chunks.extend(
        [
            chunk(claim, "The simulation uses overlapping patches.", ident="method", section="Methods"),
            chunk(
                claim,
                "The simulation takes 10 seconds against 500 seconds for the baseline.",
                ident="result",
                section="Results",
            ),
            chunk(
                claim,
                "However, the simulation is only faster for large domains.",
                ident="limit",
                section="Discussion",
            ),
        ]
    )
    selected = {p["source_id"] for p in claim_passages(paper, claim)}
    assert {"manuscript_method", "manuscript_result", "manuscript_limit"} <= selected


def test_citation_locations_number_ranges_author_year_and_suffix(claim):
    text = "We follow Smith et al. (2010a) to simulate structures. Alternatives [2, 4–6] were compared."
    body = chunk(claim, text)
    a = Reference(reference_id="R1", raw_text="Smith (2010a)", author="Smith", year=2010, year_suffix="a")
    b = a.model_copy(update={"year_suffix": "b"})
    assert len(locate_citations(a, [body])) == 1
    assert not locate_citations(b, [body])
    numeric = Reference(reference_id="R5", raw_text="[5] Work", label="5")
    found = locate_citations(numeric, [body])
    assert len(found) == 1 and found[0].marker == "[2, 4–6]"
    loc = found[0].location
    assert body.text[loc.start : loc.end] == found[0].text
    assert not locate_citations(numeric, [body.model_copy(update={"role": "reference"})])


async def test_reference_scoring_uses_context_and_keeps_every_reference(paper, claim, monkeypatch):
    paper.chunks = [
        chunk(
            claim,
            "We use Smith (2010) for conditional simulation; Jones (2011) concerns unrelated pottery.",
            ident="body",
        ),
        chunk(
            claim,
            "Smith, A. (2010), Conditional simulation.\nJones, B. (2011), Medieval pottery.\nBrown, C. (2012), Regional maps.",
            "reference",
            "refs",
        ),
    ]
    monkeypatch.setattr("papercheck.services.review.resolve_references", AsyncMock(return_value={}))

    class Scorer:
        async def structured(self, task, system, payload, schema):
            rows = []
            # Brown (2012) is never cited in the text, so it is not sent for a model judgement.
            assert [item["reference_id"] for item in payload["references"]] == ["R1", "R2"]
            for item, score in zip(payload["references"], [91, 13], strict=True):
                rows.append(
                    {
                        "reference_id": item["reference_id"],
                        "score": score,
                        "role": "Method" if score > 80 else "Peripheral",
                        "rationale": "Assessment of the actual citation sentence.",
                        "evidence": [
                            {
                                "source_id": item["contexts"][0]["source_id"],
                                "source_text": item["contexts"][0]["citing_sentence"],
                            }
                        ]
                        if item["contexts"]
                        else [],
                        "limitations": ["Source text unavailable."],
                    }
                )
            return schema.model_validate({"scores": rows})

    reports = await review_references(paper, [claim], [], None, Scorer())
    assert len(reports) == 3
    assert [r.relevance_score for r in reports] == [91, 13, 50]
    assert [r.score_method for r in reports] == ["model", "model", "unassessed"]
    assert reports[0].contexts[0].location.section == "Methods"
    assert all(r.limitations for r in reports)


async def test_quota_circuit_stops_repeated_calls_and_keeps_embeddings_separate():
    raw = AsyncMock()
    raw.structured.side_effect = ProviderError("Gemini HTTP 429 quota exceeded")
    raw.embed.return_value = [[1, 0]]
    model = ManagedModel(raw, concurrency=1)
    for _ in range(5):
        with pytest.raises(ProviderError):
            await model.structured("task", "prompt", {}, ClaimBatch)
    assert raw.structured.call_count == 1
    assert await model.embed(["test"]) == [[1, 0]]


async def test_model_concurrency_is_bounded_without_serializing_every_request():
    active = peak = 0

    class Slow:
        async def structured(self, *args):
            nonlocal active, peak
            active += 1
            peak = max(active, peak)
            await asyncio.sleep(0.02)
            active -= 1
            return ClaimBatch(claims=[])

    model = ManagedModel(Slow(), concurrency=2)
    await asyncio.gather(*(model.structured() for _ in range(8)))
    assert peak == 2


@respx.mock
async def test_published_manuscript_metrics_preserve_database_and_retrieval_date(settings, paper):
    paper.doi = "10.1234/metrics"
    respx.get("https://api.crossref.org/works/10.1234%2Fmetrics").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {
                    "DOI": paper.doi,
                    "title": [paper.title],
                    "is-referenced-by-count": 40,
                    "published": {"date-parts": [[2020, 1, 2]]},
                }
            },
        )
    )
    respx.get("https://api.openalex.org/works/https://doi.org/10.1234/metrics").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "https://openalex.org/W123",
                "doi": "https://doi.org/10.1234/metrics",
                "cited_by_count": 52,
                "counts_by_year": [{"year": 2025, "cited_by_count": 12}],
                "fwci": 1.7,
                "citation_normalized_percentile": {"value": 0.88},
            },
        )
    )
    http = AuditedHTTP(settings, Store(settings.data_dir))
    try:
        result = await enrich_paper(paper, http)
        assert [m.cited_by_count for m in result.citation_metrics] == [40, 52]
        assert result.citation_metrics[1].citation_percentile == 88
        assert result.citation_metrics[1].counts_by_year[0]["cited_by_count"] == 12
        assert result.citation_metrics[0].retrieved_at
    finally:
        await http.close()


@respx.mock
async def test_native_anthropic_contract_caching_and_secret_redaction(settings):
    settings.anthropic_api_key = "anthropic-test-secret"
    route = respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "test",
                "model": settings.anthropic_model,
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": '{"claims":[]}'}],
                "usage": {"input_tokens": 10},
            },
        )
    )
    store = Store(settings.data_dir)
    model = AnthropicProvider(settings, store, "anthropic_test")
    try:
        for _ in range(2):
            assert (await model.structured("test", "extract", {}, ClaimBatch)).claims == []
        assert route.call_count == 1
        body = json.loads(route.calls.last.request.content)
        assert body["output_config"]["format"]["type"] == "json_schema"
        assert "anthropic-test-secret" not in "".join(
            p.read_text("utf-8") for p in store.run_dir("anthropic_test").glob("*.json")
        )
    finally:
        await model.close()


@respx.mock
@pytest.mark.parametrize("name", list(PROVIDER_PRESETS))
async def test_popular_providers_use_their_own_key_endpoint_and_json_mode(settings, name):
    settings.extra_providers[name] = {"model": "account-model", "api_key": "test-" + name}
    endpoint = PROVIDER_PRESETS[name][1].rstrip("/") + "/chat/completions"
    route = respx.post(endpoint).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chat-test",
                "object": "chat.completion",
                "created": 0,
                "model": "account-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"claims":[]}'},
                        "finish_reason": "stop",
                    }
                ],
            },
        )
    )
    model = create_model(settings, Store(settings.data_dir), "provider_test", "live", name)
    try:
        assert (await model.structured("test", "extract", {}, ClaimBatch)).claims == []
        assert route.calls.last.request.headers["Authorization"] == "Bearer test-" + name
        response_format = json.loads(route.calls.last.request.content)["response_format"]
        from papercheck.providers.openai_provider import SCHEMA_CONSTRAINED

        if name in SCHEMA_CONSTRAINED:
            assert response_format["type"] == "json_schema" and response_format["json_schema"]["strict"]
        else:
            assert response_format == {"type": "json_object"}
    finally:
        await model.close()


def test_configure_providers_without_restart_does_not_expose_keys(settings, monkeypatch):
    with TestClient(create_app(settings)) as client:
        for name in ("gemini", "openai", "anthropic", *PROVIDER_PRESETS):
            response = client.post(
                "/api/providers/configure",
                json={
                    "provider": name,
                    "model": "account-model",
                    "api_key": "private-test-key",
                    "remember": False,
                },
            )
            assert response.status_code == 200
            health = client.get("/api/health")
            assert health.json()["providers"][name]["ready"]
            assert "private-test-key" not in response.text + health.text
        response = client.post("/api/providers/configure", json={"api_key": "private-test-key"})
        assert response.status_code == 422 and "private-test-key" not in response.text
        assert not list(Path(settings.data_dir).rglob(".env"))


async def test_daily_quota_does_not_sleep_or_retry(settings, monkeypatch):
    from google.genai import errors

    settings.gemini_api_key = "test-key"
    model = GeminiProvider(settings, Store(settings.data_dir), "daily_quota")
    error = errors.APIError(
        429,
        {
            "error": {
                "message": "Daily quota exceeded",
                "details": [
                    {"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}
                ],
            }
        },
    )
    operation = AsyncMock(side_effect=error)
    sleep = AsyncMock()
    monkeypatch.setattr("papercheck.providers.gemini_provider.asyncio.sleep", sleep)
    try:
        with pytest.raises(ProviderError):
            await model._retry(operation)
        assert operation.call_count == 1
        sleep.assert_not_called()
    finally:
        await model.close()


async def test_connection_error_is_retried_without_echoing_credentials(settings, monkeypatch):
    settings.gemini_api_key = "test-key"
    model = GeminiProvider(settings, Store(settings.data_dir), "connection_retry")
    operation = AsyncMock(side_effect=[httpx.ConnectError("DNS lookup failed"), "success"])
    monkeypatch.setattr("papercheck.providers.gemini_provider.asyncio.sleep", AsyncMock())
    try:
        assert await model._retry(operation) == "success"
        assert operation.call_count == 2
    finally:
        await model.close()


async def test_fast_local_ranking_needs_no_embedding_provider(claim, candidate):
    unrelated = candidate.model_copy(
        update={
            "candidate_id": "wrong",
            "title": "Ancient pottery",
            "abstract": "Decorative ceramics and archaeology.",
        }
    )
    ranking, semantic = await rank_candidates(claim, [unrelated, candidate], None, 12)
    assert ranking[0].candidate_id == candidate.candidate_id
    assert semantic is False
