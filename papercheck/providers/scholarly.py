"""Scholarly metadata over HTTP: the audited, cached client (AuditedHTTP) and the OpenAlex/Crossref adapters.

Used by the pipeline and services for literature searches, reference lookups, citing works and the
metadata enrichment of the uploaded paper. Also defines ProviderError, raised by all providers.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import quote

import httpx
from defusedxml.ElementTree import fromstring
from rapidfuzz.fuzz import ratio

from ..models import Candidate, CitationMetrics, ParsedPaper, Retrieval, SearchQuery, utcnow
from ..settings import Settings
from ..storage import Store
from ..text import canonical_title, date_parts, normalize, normalize_doi, stable_id

log = logging.getLogger(__name__)


class ProviderError(RuntimeError):
    """An external service (scholarly API or AI provider) failed; the message is safe to show to the user."""

    pass


def request_pace(headers) -> float:
    """Seconds between requests that a host advertises, e.g. Crossref's 'limit 1, interval 1s'."""
    try:
        limit = int(headers.get("x-rate-limit-limit", ""))
        interval = float(headers.get("x-rate-limit-interval", "").removesuffix("s"))
    except ValueError:
        return 0.0
    return interval / limit if limit > 0 else 0.0


class AuditedHTTP:
    """Shared GET client for scholarly APIs: 24-hour cache, de-duplicated requests, pacing and retries.

    Each request (or cache hit) is written as a "retrieval_NNNN" audit artifact when `run_id` is set.
    `hosts` keeps per-host state: cooldown end, advertised pace, throttle count and whether the host
    is paused for the rest of the run.
    """

    def __init__(self, settings: Settings, store: Store, run_id: str | None = None):
        self.settings, self.store, self.run_id = settings, store, run_id
        self.sequence = 0
        # Running fetch tasks by cache key, so identical concurrent requests share one HTTP call.
        self.inflight = {}
        self.hosts = {}
        self.request_metrics = []
        self.semaphore = asyncio.Semaphore(settings.retrieval_concurrency)
        # Crossref limits concurrent requests per client: one in its public pool, three in
        # its polite pool (requests carrying a mailto). Exceeding it returns HTTP 429.
        self.host_slots = {
            "api.crossref.org": asyncio.Semaphore(3 if settings.crossref_mailto else 1)
        }
        # Background lookups enter a host's queue one at a time, so searches queued meanwhile go first.
        self.background_gates = {host: asyncio.Semaphore(1) for host in self.host_slots}
        self.client = httpx.AsyncClient(
            timeout=settings.request_timeout, headers={"User-Agent": "PaperCheck/0.1"}
        )

    async def close(self):
        """Cancel any fetches still running and close the HTTP client."""
        tasks = list(self.inflight.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.inflight.clear()
        await self.client.aclose()

    async def get(
        self, url: str, params: dict | None = None, headers: dict | None = None, *, background=False
    ) -> tuple[dict, datetime]:
        """Return (JSON response, time fetched) for a GET request, from the cache when under 24 hours old.

        `background=True` marks low-priority lookups (bibliography resolution) that yield to searches
        on rate-limited hosts. Raises ProviderError when the host fails or is paused for this run.
        """
        params = {k: v for k, v in (params or {}).items() if v is not None and v != ""}
        # Keys and contact addresses are excluded from audit files and cache identifiers.
        public = {k: v for k, v in params.items() if k not in {"api_key", "email", "mailto"}}
        key = json.dumps([url, public], sort_keys=True)
        cached = self.store.cache_get("http", key)
        if cached and (utcnow() - datetime.fromisoformat(cached["fetched_at"])).total_seconds() < 86400:
            self.record({"url": url, "params": public, "cache_hit": True, **cached})
            return cached["response"], datetime.fromisoformat(cached["fetched_at"])
        if key not in self.inflight:
            self.inflight[key] = asyncio.create_task(
                self._fetch(url, params, headers, key, public, background)
            )
        task = self.inflight[key]
        # shield: one caller being cancelled (e.g. by a step time budget) must not cancel the fetch
        # that other callers are also waiting for.
        try:
            return await asyncio.shield(task)
        finally:
            if task.done():
                self.inflight.pop(key, None)

    async def _fetch(self, url, params, headers, key, public, background=False):
        """Perform the request with up to 3 attempts, honouring per-host slots, pace and cooldowns.

        A 429 sets a cooldown from Retry-After; a daily-quota 429 (or three throttles in a row) pauses
        the host for the run. 5xx and network errors back off 1 s, then 2 s; other 4xx fail at once.
        """
        host = httpx.URL(url).host
        slot = self.host_slots.get(host) or contextlib.nullcontext()
        gate = (self.background_gates.get(host) if background else None) or contextlib.nullcontext()
        state = self.hosts.setdefault(host, {"blocked": False, "until": 0.0, "throttles": 0})
        started = time.monotonic()
        error = "Unknown provider error"
        for attempt in range(3):
            if state["blocked"]:
                self.record(
                    {
                        "url": url,
                        "params": public,
                        "skipped": True,
                        "error": state.get("reason", "provider paused"),
                    }
                )
                raise ProviderError(
                    f"{host}: unavailable for this run after repeated throttling or exhausted allowance"
                )
            queued = time.monotonic()
            status = None
            sent = None
            try:
                async with gate, slot:
                    # Wait out a cooldown or the host's advertised request pace, including either
                    # one set by another response while this request queued.
                    wait = max(state["until"], state.get("next_send", 0.0)) - time.monotonic()
                    # Waits longer than 10 s would stall the step; fail this request instead.
                    if wait > 10:
                        raise ProviderError(f"{host}: rate-limited; retry window exceeds this request budget")
                    if wait > 0:
                        await asyncio.sleep(wait)
                    async with self.semaphore:
                        if state["blocked"]:
                            raise ProviderError(f"{host}: provider paused for this run")
                        sent = time.monotonic()
                        response = await self.client.get(url, params=params, headers=headers)
                        state["next_send"] = sent + request_pace(response.headers)
                status = response.status_code
                metric = {
                    "host": host,
                    "attempt": attempt + 1,
                    "status": status,
                    "queue_seconds": round(sent - queued, 4),
                    "request_seconds": round(time.monotonic() - sent, 4),
                }
                self.request_metrics.append(metric)
                self.record({"url": url, "params": public, "request_metrics": metric})
                if status == 429:
                    state["throttles"] += 1
                    remaining = response.headers.get("X-RateLimit-Remaining")
                    raw_delay = response.headers.get("Retry-After", "2")
                    try:
                        delay = max(1, float(raw_delay))
                    except ValueError:
                        try:
                            delay = max(1, (parsedate_to_datetime(raw_delay) - utcnow()).total_seconds())
                        except (ValueError, TypeError):
                            delay = 2
                    state["until"] = time.monotonic() + delay
                    # OpenAlex reports daily credits; another host's remaining=0
                    # may mean only its short request-rate window is exhausted.
                    daily = bool(re.search(r"daily|per.day|credit budget", response.text[:2000], re.I)) or (
                        host == "api.openalex.org" and remaining == "0"
                    )
                    state["reason"] = (
                        "exhausted daily allowance" if daily else "repeated temporary throttling"
                    )
                    # Temporary throttles pause a host only when they repeat without a success between.
                    state["blocked"] = daily or state["throttles"] >= 3
                    error = (
                        "HTTP 429: exhausted daily allowance" if daily else "HTTP 429: temporary rate limit"
                    )
                    if state["blocked"] or delay > 10:
                        break
                    continue
                # OpenAlex answered, but this was the last request of today's allowance.
                if host == "api.openalex.org" and response.headers.get("X-RateLimit-Remaining") == "0":
                    state.update(blocked=True, reason="exhausted daily allowance")
                response.raise_for_status()
                payload = response.json()
                state["throttles"] = 0
                fetched = utcnow()
                entry = {"fetched_at": fetched.isoformat(), "response": payload}
                self.store.cache_put("http", key, entry)
                self.record(
                    {
                        "url": url,
                        "params": public,
                        "cache_hit": False,
                        **entry,
                        "elapsed_seconds": round(time.monotonic() - started, 4),
                    }
                )
                return payload, fetched
            except (httpx.HTTPError, ValueError) as exc:
                # The request was sent but no response arrived (timeout, connection reset): log its timing.
                if status is None and sent is not None:
                    metric = {
                        "host": host,
                        "attempt": attempt + 1,
                        "status": None,
                        "error": type(exc).__name__,
                        "queue_seconds": round(sent - queued, 4),
                        "request_seconds": round(time.monotonic() - sent, 4),
                    }
                    self.request_metrics.append(metric)
                    self.record({"url": url, "params": public, "request_metrics": metric})
                error = (
                    f"HTTP {exc.response.status_code}"
                    if isinstance(exc, httpx.HTTPStatusError)
                    else type(exc).__name__
                )
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                    break
                if attempt < 2:
                    await asyncio.sleep(2**attempt)
        self.record(
            {
                "url": url,
                "params": public,
                "error": error,
                "attempted_at": utcnow().isoformat(),
                "elapsed_seconds": round(time.monotonic() - started, 4),
            }
        )
        raise ProviderError(f"{host}: {error}")

    def record(self, entry: dict):
        """Save one audit entry as a numbered retrieval artifact of the current run (no-op without a run)."""
        if self.run_id:
            self.sequence += 1
            self.store.artifact(self.run_id, f"retrieval_{self.sequence:04d}", entry)


def unpack_abstract(index: dict | None) -> str | None:
    """Rebuild abstract text from OpenAlex's inverted index (word -> positions); None if empty."""
    if not index:
        return None
    pairs = [
        (position, word)
        for word, positions in index.items()
        for position in positions
        if isinstance(position, int) and 0 <= position < 100000
    ]
    return " ".join(word for _, word in sorted(pairs)) or None


def crossref_dates(work: dict):
    """Return the publication-type dates of a Crossref work (online, print, posted, published, issued)."""
    values = []
    for key in ("published-online", "published-print", "posted", "published", "issued"):
        parts = (work.get(key) or {}).get("date-parts", [[]])[0]
        value = date_parts(parts, f"Crossref {key}", key)
        if value:
            values.append(value)
    # Do not use DOI creation, indexing, acceptance or update dates as publication dates.
    return values


def version_dois(work: dict) -> list[str]:
    """Return DOIs that Crossref links as preprints or other versions of the same work."""
    ids = []
    for relation in ("has-preprint", "is-preprint-of", "has-version", "is-version-of", "is-identical-to"):
        for item in (work.get("relation") or {}).get(relation, []):
            value = normalize_doi(item.get("id"))
            if value:
                ids.append(value)
    return ids


def from_openalex(work: dict, retrieval: Retrieval | None = None) -> Candidate:
    """Convert an OpenAlex work record into a Candidate, recording how it was retrieved."""
    doi = normalize_doi(work.get("doi"))
    raw_date = work.get("publication_date")
    parts = [int(p) for p in raw_date.split("-")] if raw_date else []
    # OpenAlex can fill missing month/day with January 1. Keep those dates conservative.
    if len(parts) == 3 and parts[1:] == [1, 1]:
        parts = parts[:1]
    published = date_parts(parts, "OpenAlex publication_date")
    location = work.get("primary_location") or {}
    source = location.get("source") or {}
    urls = [
        loc["pdf_url"]
        for loc in [work.get("best_oa_location") or {}, *(work.get("locations") or [])]
        if loc.get("is_oa") and loc.get("pdf_url")
    ]
    return Candidate(
        candidate_id=stable_id(doi or work.get("id") or work["title"]),
        title=work.get("title") or "Untitled",
        authors=[a.get("author", {}).get("display_name", "") for a in work.get("authorships", [])],
        doi=doi,
        year=work.get("publication_year"),
        publication_date=published,
        venue=source.get("display_name"),
        citation_count=work.get("cited_by_count") or 0,
        abstract=unpack_abstract(work.get("abstract_inverted_index")),
        url=work.get("doi") or work.get("id") or "https://openalex.org",
        source_ids=[work["id"]] if work.get("id") else [],
        oa_pdf_urls=list(dict.fromkeys(urls)),
        retrievals=[retrieval] if retrieval else [],
    )


def from_crossref(work: dict, retrieval: Retrieval | None = None) -> Candidate:
    """Convert a Crossref work record into a Candidate, dated by its earliest publication date."""
    doi = normalize_doi(work.get("DOI"))
    dates = crossref_dates(work)
    published = min(dates, key=lambda d: (d.earliest, d.latest), default=None)
    abstract = work.get("abstract")
    if abstract:
        try:
            abstract = normalize(" ".join(fromstring(abstract).itertext()))
        except Exception:
            abstract = None  # Unparseable JATS is never sent as evidence.
    return Candidate(
        candidate_id=stable_id(doi or str(work.get("title"))),
        title=(work.get("title") or ["Untitled"])[0],
        authors=[normalize(f"{a.get('given', '')} {a.get('family', '')}") for a in work.get("author", [])],
        doi=doi,
        year=published.earliest.year if published else None,
        publication_date=published,
        venue=(work.get("container-title") or [None])[0],
        citation_count=work.get("is-referenced-by-count") or 0,
        abstract=abstract,
        url=work.get("URL") or (f"https://doi.org/{doi}" if doi else "https://crossref.org"),
        source_ids=[f"doi:{doi}"] if doi else [],
        version_ids=version_dois(work),
        retrievals=[retrieval] if retrieval else [],
    )


class OpenAlex:
    """OpenAlex works API (uses the optional OpenAlex API key from settings)."""

    def __init__(self, http: AuditedHTTP):
        self.http = http

    async def search(self, query: SearchQuery, cutoff: date) -> list[Candidate]:
        """Full-text search for up to 50 works published before `cutoff`."""
        headers = (
            {"Authorization": f"Bearer {self.http.settings.openalex_api_key}"}
            if self.http.settings.openalex_api_key
            else {}
        )
        raw, fetched = await self.http.get(
            "https://api.openalex.org/works",
            {
                "search": query.text,
                "filter": f"to_publication_date:{cutoff - timedelta(days=1)}",
                "per_page": 50,
            },
            headers,
        )
        provenance = Retrieval(
            query_id=query.query_id, query=query.text, provider="OpenAlex", retrieved_at=fetched
        )
        return [from_openalex(work, provenance) for work in raw.get("results", [])]

    async def hydrate(self, candidates: list[Candidate]) -> list[Candidate]:
        """Resolve Crossref-only DOI records to OpenAlex abstracts and OA locations in batches."""
        missing = list(
            dict.fromkeys(
                c.doi
                for c in candidates
                if c.doi and not any("openalex.org/" in identifier for identifier in c.source_ids)
            )
        )
        headers = (
            {"Authorization": f"Bearer {self.http.settings.openalex_api_key}"}
            if self.http.settings.openalex_api_key
            else {}
        )
        enriched = []
        # Up to 75 DOIs per request (OR-filter), with a short pause between batches.
        for offset in range(0, len(missing), 75):
            ids = missing[offset : offset + 75]
            raw, fetched = await self.http.get(
                "https://api.openalex.org/works",
                {"filter": "doi:" + "|".join("https://doi.org/" + value for value in ids), "per_page": 100},
                headers,
            )
            for work in raw.get("results", []):
                doi = normalize_doi(work.get("doi"))
                enriched.append(
                    from_openalex(
                        work,
                        Retrieval(
                            query_id="metadata_" + stable_id(doi or work["id"]),
                            query="doi:" + (doi or work["id"]),
                            provider="OpenAlex metadata",
                            retrieved_at=fetched,
                        ),
                    )
                )
            await asyncio.sleep(0.25)
        return enriched

    async def citing(self, paper: ParsedPaper) -> list[Candidate]:
        """Return up to 50 most-cited later works that cite `paper` (needs its DOI); two HTTP requests."""
        if not paper.doi:
            return []
        headers = (
            {"Authorization": f"Bearer {self.http.settings.openalex_api_key}"}
            if self.http.settings.openalex_api_key
            else {}
        )
        work, _ = await self.http.get(
            "https://api.openalex.org/works/https://doi.org/" + paper.doi, headers=headers
        )
        identifier = work.get("id", "").rsplit("/", 1)[-1]
        if not identifier:
            return []
        raw, fetched = await self.http.get(
            "https://api.openalex.org/works",
            {
                "filter": f"cites:{identifier},to_publication_date:{date.today()}",
                "per_page": 50,
                "sort": "cited_by_count:desc",
            },
            headers,
        )
        provenance = Retrieval(
            query_id="validity_citing",
            query="cites:" + identifier,
            provider="OpenAlex citing works",
            retrieved_at=fetched,
        )
        return [from_openalex(w, provenance) for w in raw.get("results", [])]


class Crossref:
    """Crossref works API; the contact e-mail (mailto) selects Crossref's polite pool when set."""

    def __init__(self, http: AuditedHTTP):
        self.http = http

    async def search(self, query: SearchQuery, cutoff: date) -> list[Candidate]:
        """Bibliographic search for up to 50 works published before `cutoff`."""
        raw, fetched = await self.http.get(
            "https://api.crossref.org/works",
            {
                "query.bibliographic": query.text,
                "filter": f"until-pub-date:{cutoff - timedelta(days=1)}",
                "rows": 50,
                "mailto": self.http.settings.crossref_mailto,
            },
        )
        provenance = Retrieval(
            query_id=query.query_id, query=query.text, provider="Crossref", retrieved_at=fetched
        )
        return [from_crossref(work, provenance) for work in raw.get("message", {}).get("items", [])]

    async def work(self, doi: str) -> dict:
        """Return the Crossref record for one DOI; stores the fetch time in `last_fetched`."""
        raw, self.last_fetched = await self.http.get(
            "https://api.crossref.org/works/" + quote(doi, safe=""),
            {"mailto": self.http.settings.crossref_mailto},
        )
        return raw["message"]


async def enrich_paper(paper: ParsedPaper, http: AuditedHTTP) -> ParsedPaper:
    """Complete the uploaded paper's metadata online and return it (modified in place).

    Crossref (by DOI, else a close title match) gives DOI, title, authors, dates and linked versions;
    OpenAlex adds citation metrics. Failures become warnings on the paper rather than errors.
    """
    crossref = Crossref(http)
    try:
        if paper.doi:
            work = await crossref.work(paper.doi)
        else:
            raw, _ = await http.get(
                "https://api.crossref.org/works",
                {"query.title": paper.title, "rows": 3, "mailto": http.settings.crossref_mailto},
            )
            # Accept a title-search result only when the normalised titles are nearly identical.
            matches = [
                w
                for w in raw["message"]["items"]
                if ratio(canonical_title(paper.title), canonical_title((w.get("title") or [""])[0])) >= 92
            ]
            if not matches:
                paper.warnings.append(
                    "No confident metadata match. Confirm the title and supply a cutoff date."
                )
                return paper
            work = matches[0]
        paper.doi = normalize_doi(work.get("DOI")) or paper.doi
        paper.citation_metrics = [
            CitationMetrics(
                provider="Crossref",
                source_url="https://api.crossref.org/works/" + quote(paper.doi or "", safe=""),
                retrieved_at=getattr(crossref, "last_fetched", utcnow()),
                cited_by_count=work.get("is-referenced-by-count"),
            )
        ]
        paper.title = (work.get("title") or [paper.title])[0]
        paper.authors = from_crossref(work).authors
        paper.dates.extend(crossref_dates(work))
        paper.related_version_ids = version_dois(work)
        # Dates of linked versions (e.g. a preprint) can make the first public release earlier.
        for version in paper.related_version_ids[:3]:
            try:
                paper.dates.extend(
                    d.model_copy(
                        update={
                            "kind": "linked_version:" + d.kind,
                            "source": f"Linked version {version}: {d.source}",
                        }
                    )
                    for d in crossref_dates(await crossref.work(version))
                )
            except ProviderError:
                paper.warnings.append(
                    "A linked version date could not be verified; confirm the first public release."
                )
        from ..dates import reconcile_dates

        reconcile_dates(paper)
        http.record({"metadata_enrichment": paper.model_dump(mode="json", exclude={"chunks"})})
    except ProviderError as exc:
        paper.warnings.append(f"Metadata lookup unavailable: {exc}. PDF metadata retained.")
    if paper.doi:
        try:
            url = "https://api.openalex.org/works/https://doi.org/" + paper.doi
            raw, fetched = await http.get(
                url,
                headers={"Authorization": f"Bearer {http.settings.openalex_api_key}"}
                if http.settings.openalex_api_key
                else {},
            )
            if normalize_doi(raw.get("doi")) == paper.doi:
                percentile = (raw.get("citation_normalized_percentile") or {}).get("value")
                paper.citation_metrics = [m for m in paper.citation_metrics if m.provider != "OpenAlex"]
                paper.citation_metrics.append(
                    CitationMetrics(
                        provider="OpenAlex",
                        source_url=raw.get("id") or url,
                        retrieved_at=fetched,
                        cited_by_count=raw.get("cited_by_count"),
                        counts_by_year=[
                            {"year": row["year"], "cited_by_count": row["cited_by_count"]}
                            for row in raw.get("counts_by_year", [])
                            if "cited_by_count" in row
                        ],
                        fwci=raw.get("fwci"),
                        citation_percentile=percentile * 100 if percentile is not None else None,
                    )
                )
        except ProviderError as exc:
            paper.warnings.append(f"OpenAlex citation metrics unavailable: {exc}")
    return paper


async def enrich_paper_bounded(paper, http, timeout=12):
    """Run enrich_paper with a time limit, so optional online metadata never blocks a readable manuscript.

    On timeout the paper keeps its PDF metadata, gets a warning and has its dates reconciled.
    """
    import asyncio

    from ..dates import reconcile_dates

    try:
        return await asyncio.wait_for(enrich_paper(paper, http), timeout=timeout)
    except TimeoutError:
        paper.warnings.append(
            "Online metadata lookup timed out; available PDF and metadata dates retained. Confirm the publication date and originality cutoff."
        )
        return reconcile_dates(paper)
