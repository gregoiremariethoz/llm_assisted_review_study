"""Orchestrates one analysis run, from the parsed paper to the saved CheckResult.

Runs the per-claim stages (claims, search, ranking, full text, comparison, falsification) with the
paper-level reviews (citation support, references, study design, optional general LLM assessment)
as parallel background tasks. execute_run is called by api.py, cli.py and the evaluation scripts.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import logging
import re
import time
from collections import Counter
from concurrent.futures import Executor
from datetime import date, timedelta
from itertools import zip_longest

from .models import (
    Candidate,
    CheckResult,
    Classification,
    Coverage,
    GeneralLLMAssessment,
    RunReport,
    RunState,
    utcnow,
)
from .parser import abstract_text
from .providers.demo import DemoLiterature
from .providers.factory import create_model
from .providers.openai_provider import PROMPT_VERSION
from .providers.scholarly import AuditedHTTP, Crossref, OpenAlex, ProviderError, enrich_paper_bounded
from .report_digest import claim_name
from .services.activity import claim_activity, compact
from .services.citation_support import review_citation_support
from .services.claim_inventory import extract_inventory
from .services.claims import generate_queries, validity_queries
from .services.comparison import assess_claim, compare_candidates
from .services.evidence import (
    abstract_source,
    fetch_fulltext,
    is_declared_test_document,
    local_catalog,
    matches_paper,
    select_passages,
)
from .services.falsification import review_claims
from .services.general_review import general_review
from .services.methods import review_methods
from .services.ranking import assess_eligibility, match_citation, merge_candidates, rank_candidates
from .services.references import extract_references
from .services.review import resolve_references, review_references
from .services.targeted import TargetedRetriever
from .settings import ROOT, Settings, current_depth
from .storage import Store
from .text import meaningful_tokens, normalize_doi, overlap_ratio

log = logging.getLogger(__name__)

# Automatic sources per claim (when the user sets no number). In saved runs every external source
# quoted by a falsification finding, and 84% of earlier works judged overlapping, ranked in the top
# five; unresolved claims then get up to two targeted documents.
AUTO_SOURCES = 4
AUTO_MAX_SOURCES = 6


def initial_sources(limit, abstract_first):
    """Sources each claim starts with: AUTO_SOURCES when no limit is set (Auto), else the limit, less
    up to two slots that Abstract first keeps for targeted documents (at least one remains)."""
    if limit is None:
        return AUTO_SOURCES
    return max(1, limit - min(2, limit - 1)) if abstract_first else limit


class NoveltyChecker:
    """Runs every stage of one analysis and returns its CheckResult.

    Holds the run's audited HTTP client, model client, background tasks and timings; each stage
    saves its artifacts to the run's audit archive. The name dates from the novelty-only checker.
    """

    def __init__(self, settings: Settings, store: Store, state: RunState, pool: Executor):
        """Create the audited literature HTTP client and the model client; no request is made yet."""
        self.settings, self.store, self.state, self.pool = settings, store, state, pool
        self.http = AuditedHTTP(settings, store, state.run_id)
        self.demo = state.config.mode == "demo"
        # Evaluation runs may withhold works that would reveal the expected answer.
        self.excluded = frozenset(filter(None, map(normalize_doi, state.config.excluded_dois)))
        self.model = create_model(settings, store, state.run_id, state.config.mode, state.config.provider)
        self.started = self.stage_started = time.monotonic()
        self.current_stage = None
        self.timings = {}
        self.intervals = []
        # Tasks started by launch(); run() cancels any still pending when the analysis ends.
        self.background = []
        # TargetedRetriever (abstract_first and full_papers only); its HTTP client is closed in run().
        self.targeted = None
        # Seconds shown in each UI stage; stages overlap, so these differ from `timings`.
        self.display_timings = {}

    def progress(self, stage: str, fraction: float, message: str):
        """Record stage, progress and message on the run state and save it for the UI to poll.

        Also accumulates the time displayed for each UI stage (saved as display_stage_times).
        """
        if stage != self.current_stage:
            now = time.monotonic()
            if self.current_stage:
                self.display_timings[self.current_stage] = (
                    self.display_timings.get(self.current_stage, 0) + now - self.stage_started
                )
            self.current_stage, self.stage_started = stage, now
        self.state.status, self.state.stage = "running", stage
        # Parallel stages may report out of order; max() keeps the progress bar from moving back.
        self.state.progress, self.state.message = max(self.state.progress, fraction), compact(message, 260)
        self.state.elapsed_seconds = round(time.monotonic() - self.started, 2)
        self.store.save_run(self.state)
        log.info("run=%s stage=%s progress=%.2f %s", self.state.run_id, stage, fraction, message)

    def save(self, name: str, value):
        """Write one named JSON artifact to this run's audit archive (.papercheck/runs/<run_id>)."""
        self.store.artifact(self.state.run_id, name, value)

    async def timed(self, name, operation):
        """Await an operation; add its duration to timings[name] and its span to stage_intervals."""
        start = time.monotonic()
        outcome = "complete"
        try:
            return await operation
        except BaseException:
            outcome = "interrupted_or_failed"
            raise
        finally:
            end = time.monotonic()
            self.timings[name] = round(self.timings.get(name, 0) + end - start, 3)
            self.intervals.append(
                {
                    "stage": name,
                    "start_seconds": start - self.started,
                    "end_seconds": end - self.started,
                    "status": outcome,
                }
            )

    def launch(self, name, operation):
        """Start an operation as a timed background task; run() cancels it if still pending."""
        task = asyncio.create_task(self.timed(name, operation))
        self.background.append(task)
        return task

    async def bounded(self, operation, seconds, fallback, warning):
        """Await an operation within `seconds`; on a provider error or timeout, record a warning on
        the run and return `fallback`, so one slow lookup cannot fail the whole analysis."""
        try:
            return await asyncio.wait_for(operation, seconds)
        except (ProviderError, TimeoutError) as exc:
            self.state.warnings.append(warning + ": " + (str(exc) or "time budget reached"))
            return fallback

    async def run(self, paper) -> CheckResult:
        """Run the analysis; whatever the outcome, cancel leftover tasks, save the timing and
        request-metric artifacts and close the HTTP and model clients."""
        try:
            return await self._run(paper)
        finally:
            for task in self.background:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*self.background, return_exceptions=True)
            if self.targeted:
                await self.targeted.close()
            if self.current_stage:
                self.display_timings[self.current_stage] = (
                    self.display_timings.get(self.current_stage, 0) + time.monotonic() - self.stage_started
                )
            for stage, seconds in self.display_timings.items():
                self.timings.setdefault(stage, round(seconds, 3))
            self.save(
                "display_stage_times",
                {
                    "note": "Time displayed in each UI stage; overlapping work is measured separately in stage_intervals.",
                    "seconds": self.display_timings,
                },
            )
            self.timings["total"] = round(time.monotonic() - self.started, 2)
            self.save("timings", self.timings)
            self.save("stage_intervals", self.intervals)
            self.save(
                "request_metrics",
                {"literature": self.http.request_metrics, "model": getattr(self.model, "metrics", [])},
            )
            await asyncio.gather(self.http.close(), self.model.close(), return_exceptions=True)

    async def _run(self, paper) -> CheckResult:
        """The stage sequence for one paper; returns the CheckResult (complete, incomplete or demo).

        Model calls and literature requests happen in the services called here. Each stage reports a
        fixed progress fraction and saves its intermediate results as artifacts.
        """
        # Retired depths (fast, balanced) run as Full papers; the saved config keeps its value.
        depth = current_depth(self.state.config.analysis_depth)
        debug = depth == "debug"
        abstract_first = depth == "abstract_first"
        # "ultrafast" below covers every abstract-based depth: shorter time budgets and abstract
        # evidence. abstract_first is one of them but still builds the local index, runs the
        # study-design review and later retrieves targeted full text.
        ultrafast = depth in {"debug", "ultrafast", "abstract_only", "abstract_first"}
        paper.references = extract_references(paper.chunks)
        local_task = None
        cited_task = citing_task = metadata_task = None
        # Claim-independent lookups start now, in the background, while the claims are identified.
        if not self.demo:
            cited_task = self.launch(
                "bibliography_metadata",
                self.bounded(
                    # Lookups finishing within the inner budget are kept; the rest bounds DOI hydration.
                    resolve_references(paper.references, [], self.http, budget=15 if ultrafast else 30),
                    20 if ultrafast else 40,
                    {},
                    "Bibliography metadata incomplete",
                ),
            )
            # Later works citing this paper (OpenAlex): candidate counterevidence for the validity check.
            citing_task = self.launch(
                "citing_works",
                self.bounded(
                    OpenAlex(self.http).citing(paper),
                    20 if ultrafast else 30,
                    [],
                    "Later citing-work retrieval incomplete",
                ),
            )
            # Locally stored PDFs (earlier uploads and Papers_pdf/), parsed in a worker as extra sources.
            if not ultrafast or abstract_first:
                local_task = self.launch(
                    "local_index",
                    asyncio.get_running_loop().run_in_executor(
                        self.pool,
                        local_catalog,
                        str(self.store.root),
                        str(ROOT / "Papers_pdf"),
                        self.settings.max_pdf_pages,
                    ),
                )
        # Publication and citation metrics of the manuscript itself; skipped when already stored.
        if not self.demo and not paper.citation_metrics:
            self.progress("manuscript_metadata", 0.01, "Looking up publication and citation metrics")
            metadata_task = self.launch("manuscript_metadata", enrich_paper_bounded(paper, self.http))
        self.progress("claims", 0.03, "Extracting located claims and recording falsifiers")
        # The manifest records versions, settings and prompt version so a saved run can be audited.
        versions = {
            name: importlib.metadata.version(name)
            for name in ("pymupdf", "openai", "google-genai", "pydantic", "scikit-learn")
        }
        self.save(
            "manifest",
            {
                "schema_version": "2.1",
                "created_at": utcnow(),
                "paper_sha256": paper.sha256,
                "config": self.state.config,
                "settings": self.settings.public_config(),
                "dependencies": versions,
                "prompt_version": PROMPT_VERSION,
                # Weights when embeddings are available. Ranking below passes no embedding model, so it
                # uses 0.65 lexical + 0.35 components instead (see services/ranking.py).
                "ranking_weights": {"lexical": 0.35, "semantic": 0.45, "components": 0.20},
                "notes": "Saved artifacts replay a run; a fresh external search/model call need not return identical results.",
            },
        )
        self.save("parsed_paper", paper)
        inventory = await self.timed(
            "claims",
            extract_inventory(
                paper,
                self.model,
                self.settings.max_claims,
                demo=self.demo,
                debug=debug,
                store=self.store,
                # Identifies the model configuration. The inventory is cached per manuscript and identity,
                # so re-running a paper with the same model makes no new identification call.
                cache_identity=None
                if self.demo
                else {
                    "provider": self.settings.resolve_provider(self.state.config.provider),
                    "model": self.settings.providers()[
                        self.settings.resolve_provider(self.state.config.provider)
                    ]["model"],
                    "gemini_thinking_level": self.settings.gemini_thinking_level,
                    "base_url": self.settings.providers()[
                        self.settings.resolve_provider(self.state.config.provider)
                    ].get("base_url", ""),
                },
                activity=lambda message: self.progress("claims", 0.04, message),
            ),
        )
        # Only the selected main claims (at most max_claims) are assessed; the others stay listed in
        # the inventory.
        claims = [c for c in inventory.claims if c.claim_id in inventory.selected_ids]
        warnings = list(inventory.warnings)
        self.save("claim_inventory", inventory)
        if debug:
            warnings.append(
                "Debug mode: at most one manuscript claim is assessed using abstract evidence. This is a limited test run, not a comprehensive review."
            )
        self.state.warnings.extend(warnings)
        self.save("claims", claims)

        async def _citation_support():
            # Needs only the bibliography metadata already being fetched for its own sake, not the
            # broad literature search below -- launched here so it runs alongside it instead of
            # waiting behind it.
            resolved = await cited_task if cited_task else {}
            return await review_citation_support(
                paper, claims, self.model, self.store, self.state.run_id, resolved, self.demo
            )

        citation_support_task = self.launch("citation_support", _citation_support())
        # Study-design review: one model call for the whole paper; skipped at abstract-only depths.
        methods_task = (
            self.launch(
                "methods", review_methods(paper, self.model, self.store, self.state.run_id, self.demo)
            )
            if not ultrafast or abstract_first
            else None
        )
        # The metadata lookup fills fields of `paper` in place; store the enriched paper.
        if metadata_task:
            await metadata_task
            self.store.save_paper(paper)
        self.save("parsed_paper", paper)
        self.progress("queries", 0.07, "Normalizing claim components and preparing search queries")
        self.save("normalized_claims", [{"claim_id": c.claim_id, "components": c.components} for c in claims])
        queries = {c.claim_id: generate_queries(c) for c in claims}
        # Abstract-based depths keep only the first two originality queries per claim.
        if ultrafast:
            queries = {key: value[:2] for key, value in queries.items()}
        self.save("queries", queries)
        # Live runs add validity queries (later counterevidence); the demo literature has none.
        if not self.demo:
            queries = {
                c.claim_id: queries[c.claim_id]
                + (validity_queries(c)[:1] if ultrafast else validity_queries(c))
                for c in claims
            }
        self.save("queries", queries)
        by_claim, coverages, rankings, validity_rankings = {}, {}, {}, {}
        search_errors = {}
        global_candidates = []
        providers = [DemoLiterature()] if self.demo else [OpenAlex(self.http), Crossref(self.http)]
        searched = 0
        self.progress("search", 0.08, "Searching prior contributions and counterevidence through today")

        async def search_claim(claim):
            """Search all providers for one claim's queries, merge and cap the results, save the pool."""
            nonlocal searched
            coverage = Coverage()
            calls = []

            async def search_query(provider, query):
                """Run one query on one provider within its time budget; on failure, record a
                warning and return no results."""
                self.progress(
                    "search",
                    0.08,
                    f"Searching {type(provider).__name__} for {claim_activity(claim)}: {compact(query.text, 90)}",
                )
                try:
                    found = await asyncio.wait_for(
                        provider.search(
                            query,
                            # Validity searches run through today; originality searches stop at the cutoff.
                            date.today() + timedelta(days=1)
                            if query.purpose == "validity"
                            else self.state.config.cutoff,
                        ),
                        timeout=20
                        if ultrafast
                        else 90,
                    )
                    if query.purpose == "validity":
                        coverage.validity_queries_succeeded += 1
                    else:
                        coverage.queries_succeeded += 1
                    return found
                except (ProviderError, TimeoutError) as exc:
                    coverage.warnings.append(
                        str(exc) or f"Query {query.query_id} exceeded its retrieval time budget."
                    )
                    search_errors.setdefault(claim.claim_id, []).append(
                        str(exc) or f"{type(provider).__name__} search exceeded its time budget"
                    )
                    return []

            for query_index, query in enumerate(queries[claim.claim_id]):
                for provider_index, provider in enumerate(providers):
                    # OpenAlex covers every query; Crossref supplements the narrowest and broadest searches.
                    if provider_index == 1 and query_index not in {0, len(queries[claim.claim_id]) - 1}:
                        continue
                    if query.purpose == "validity":
                        coverage.validity_queries_attempted += 1
                    else:
                        coverage.queries_attempted += 1
                    calls.append(search_query(provider, query))
            groups = await asyncio.gather(*calls)
            # Interleave results across queries so the cap below keeps the top hits of every query.
            interleaved = [item for row in zip_longest(*groups) for item in row if item] if groups else []
            unique = merge_candidates(interleaved)
            coverage.candidates_retrieved = len(unique)
            pool = unique[: self.settings.max_candidates]
            if len(unique) > len(pool):
                coverage.warnings.append(
                    f"Candidate pool capped at {len(pool)}; query results were interleaved before deduplication."
                )
            # Mark each candidate as prior work (before the cutoff) or not, and whether the paper cites it.
            for candidate in pool:
                assess_eligibility(candidate, paper, self.state.config.cutoff, self.excluded)
                match_citation(candidate, paper)
            by_claim[claim.claim_id] = [c.candidate_id for c in pool]
            coverages[claim.claim_id] = coverage
            self.save(f"candidates_{claim.claim_id}", pool)
            searched += 1
            self.progress(
                "search",
                0.08 + 0.28 * searched / max(1, len(claims)),
                f"Search finished for {claim_activity(claim)}; {searched}/{len(claims)} claims searched",
            )
            return pool

        pools = await self.timed("search", asyncio.gather(*(search_claim(c) for c in claims)))
        local_papers = await local_task if local_task else []
        # Local PDFs that declare themselves test documents are recorded but never used as evidence.
        excluded_tests = [p for p in local_papers if is_declared_test_document(p)]
        self.save(
            "excluded_test_sources",
            [
                {
                    "paper_id": p.paper_id,
                    "title": p.title,
                    "reason": "Explicitly declared test document; not a published scientific evidence source",
                }
                for p in excluded_tests
            ],
        )
        local_papers = [p for p in local_papers if not is_declared_test_document(p)]
        global_candidates = [candidate for pool in pools for candidate in pool]
        global_candidates = merge_candidates(global_candidates)
        cited = {}
        if not self.demo:
            local_candidates = [
                Candidate(
                    candidate_id="local_" + p.paper_id,
                    title=p.title,
                    authors=p.authors,
                    doi=p.doi,
                    year=p.publication_date.earliest.year if p.publication_date else None,
                    publication_date=p.publication_date,
                    abstract=abstract_text(p),
                    abstract_provenance="Locally supplied PDF; bounded abstract extraction.",
                    url=f"https://doi.org/{p.doi}" if p.doi else "",
                    source_ids=["local:" + p.sha256],
                )
                for p in local_papers
            ]
            citing = await citing_task
            global_candidates = merge_candidates([*global_candidates, *local_candidates, *citing])
            # Local PDFs and citing works are offered to every claim, since no query retrieved them.
            supplemental_ids = [
                c.candidate_id
                for c in global_candidates
                if any(s.startswith("local:") for s in c.source_ids)
                or any(r.query_id == "validity_citing" for r in c.retrievals)
            ]
            for claim in claims:
                by_claim[claim.claim_id] = list(dict.fromkeys(by_claim[claim.claim_id] + supplemental_ids))
            # Bibliography entries resolved to scholarly records: reference_id -> Candidate (or empty).
            cited = await cited_task
            # Explicit links in the manuscript remain usable when a textbook/technical page
            # has no abstract or DOI in scholarly metadata. Dates are not invented.
            for reference in paper.references:
                if cited.get(reference.reference_id):
                    continue
                links = re.findall(r"https?://[^\s<>]+", reference.raw_text)
                if links:
                    url = links[0].rstrip(".,;)")
                    cited[reference.reference_id] = Candidate(
                        candidate_id="cited_" + hashlib.sha256(url.encode()).hexdigest()[:16],
                        title=reference.title or reference.raw_text.split("http")[0].strip(),
                        url=url,
                        doi=reference.doi,
                        year=reference.year,
                        citation_status="cited",
                        source_ids=["manuscript_reference:" + reference.reference_id],
                    )
            cited_candidates = [candidate for candidate in cited.values() if candidate]
            global_candidates = merge_candidates([*global_candidates, *cited_candidates])
            # Seed each pool with identified cited work so established baselines remain retrievable.
            for claim in claims:
                by_claim[claim.claim_id] = list(
                    dict.fromkeys(
                        [
                            *by_claim[claim.claim_id],
                            *(candidate.candidate_id for candidate in cited_candidates),
                        ]
                    )
                )
            self.save("cited_prior_work", cited_candidates)
            # One bounded OpenAlex pass adds missing abstracts and open-access PDF links by DOI.
            self.progress("metadata", 0.37, "Enriching candidate abstracts and open-access locations by DOI")
            try:
                enrichment = await self.timed(
                    "metadata",
                    asyncio.wait_for(
                        OpenAlex(self.http).hydrate(global_candidates),
                        timeout=20 if ultrafast else 60,
                    ),
                )
                global_candidates = merge_candidates([*global_candidates, *enrichment])
                self.save("metadata_enrichment", enrichment)
            except (ProviderError, TimeoutError) as exc:
                self.state.warnings.append(
                    "Candidate metadata enrichment was incomplete: " + (str(exc) or "time budget reached")
                )
        lookup = {c.candidate_id: c for c in global_candidates}
        # Global metadata merging can refine dates; re-apply eligibility before any comparison.
        for candidate in global_candidates:
            assess_eligibility(candidate, paper, self.state.config.cutoff, self.excluded)
            match_citation(candidate, paper)
        for index, claim in enumerate(claims):
            self.progress(
                "ranking",
                0.38 + 0.12 * index / max(1, len(claims)),
                f"Ranking earlier work for claim {index + 1}/{len(claims)}: {claim.normalized_claim}",
            )
            # Originality: prior-eligible candidates only; abstract-based depths also need an abstract.
            claim_candidates = [
                lookup[cid]
                for cid in by_claim[claim.claim_id]
                if cid in lookup
                and lookup[cid].eligibility == "prior"
                and (not ultrafast or bool(lookup[cid].abstract))
            ]
            coverage = coverages[claim.claim_id]
            coverage.eligible_candidates = len(claim_candidates)
            # Lexical and claim-component ranking; no embedding calls.
            ranking, embedding_available = await rank_candidates(
                claim, claim_candidates, None, self.settings.compare_top_k
            )
            coverage.embedding_available = embedding_available
            if ultrafast:
                coverage.warnings.append(
                    "Initial lexical ranking uses abstract evidence; candidates without abstracts require targeted full-text retrieval."
                    if abstract_first
                    else "Ultrafast: lexical ranking and abstract evidence only; candidates without abstracts cannot be assessed."
                )
            rankings[claim.claim_id] = ranking
            # Validity: any validity-eligible candidate published by today, including later work.
            validity_pool = [
                lookup[cid]
                for cid in by_claim[claim.claim_id]
                if cid in lookup
                and lookup[cid].validity_eligible
                and (not ultrafast or bool(lookup[cid].abstract))
                and (
                    not lookup[cid].publication_date or lookup[cid].publication_date.earliest <= date.today()
                )
            ]
            validity_rankings[claim.claim_id], _ = await rank_candidates(
                claim, validity_pool, None, self.settings.compare_top_k
            )
        # The sources-per-claim limit covers originality and validity together, alternating between
        # the two rankings. A user-set limit: abstract_first starts below it (up to two fewer, at least
        # one) and keeps the remaining slots for targeted documents found during falsification.
        # Auto (no limit set): every claim starts with AUTO_SOURCES, and only claims whose falsification
        # lacks published evidence get targeted documents, up to AUTO_MAX_SOURCES.
        initial_cap = initial_sources(self.state.config.sources_per_claim, abstract_first)
        for claim in claims:
            cid = claim.claim_id
            allowed = []
            for pair in zip_longest(rankings[cid], validity_rankings[cid]):
                for row in pair:
                    if row and row.candidate_id not in allowed:
                        allowed.append(row.candidate_id)
            allowed = set(allowed[:initial_cap])
            rankings[cid] = [r for r in rankings[cid] if r.candidate_id in allowed]
            validity_rankings[cid] = [r for r in validity_rankings[cid] if r.candidate_id in allowed]
        self.save("rankings", rankings)
        self.save("validity_rankings", validity_rankings)
        self.save("candidates", global_candidates)
        source_lists = {candidate.candidate_id: abstract_source(candidate) for candidate in global_candidates}
        # Round-robin by rank gives each claim a fair share of the full-text budget
        # (max_fulltext_pdfs, 25 documents by default).
        fulltext_ids = []
        rank_lists = [r[c.claim_id] for c in claims for r in (rankings, validity_rankings)]
        for row in zip_longest(*rank_lists):
            for item in row:
                if item and item.candidate_id not in fulltext_ids:
                    fulltext_ids.append(item.candidate_id)
        # Try accessible candidates first and reserve bounded fallback attempts when a link fails.
        fulltext_ids.sort(
            key=lambda cid: (
                not any(matches_paper(lookup[cid], p) for p in local_papers),
                not bool(lookup[cid].oa_pdf_urls),
            )
        )
        # Up to twice the budget is queued, so failed downloads can be replaced by later candidates.
        fulltext_ids = [] if ultrafast else fulltext_ids[: self.settings.max_fulltext_pdfs * 2]
        fulltext_warnings = {}
        if not self.demo and not ultrafast:
            downloaded = 0
            download_slots = asyncio.Semaphore(self.settings.retrieval_concurrency)

            async def download(candidate_id):
                """Fetch one candidate's full text (local PDF or open-access link) within the time
                budget and add the resulting sources and warnings to the shared records."""
                nonlocal downloaded
                async with download_slots:
                    try:
                        sources, problems = await asyncio.wait_for(
                            fetch_fulltext(
                                lookup[candidate_id],
                                self.http,
                                self.store,
                                self.pool,
                                self.state.config.cutoff,
                                allow_later=True,
                                local_papers=local_papers,
                            ),
                            timeout=20 if ultrafast else 60,
                        )
                    except TimeoutError:
                        sources, problems = (
                            [],
                            ["Full-text lookup reached the time budget; available abstract retained."],
                        )
                source_lists[candidate_id].extend(sources)
                fulltext_warnings[candidate_id] = problems
                downloaded += 1
                self.progress(
                    "full_text",
                    0.51 + 0.14 * downloaded / max(1, len(fulltext_ids)),
                    f"Checked open-access source {downloaded}/{len(fulltext_ids)}: {lookup[candidate_id].title}",
                )

            self.progress("full_text", 0.51, "Retrieving open-access evidence")
            attempted = []
            successful = 0
            remaining = list(fulltext_ids)
            # Download in batches of at most retrieval_concurrency until the budget of successful
            # full texts is reached; attempts that yield no full text do not count against it.
            while remaining and successful < self.settings.max_fulltext_pdfs:
                batch = remaining[
                    : min(self.settings.retrieval_concurrency, self.settings.max_fulltext_pdfs - successful)
                ]
                remaining = remaining[len(batch) :]
                await asyncio.gather(*(download(cid) for cid in batch))
                attempted.extend(batch)
                successful += sum(any(s.kind == "full_text" for s in source_lists[cid]) for cid in batch)
            fulltext_ids = attempted
        self.save(
            "fulltext_status",
            {
                "attempted_candidates": fulltext_ids if not self.demo else [],
                "warnings": fulltext_warnings,
                "demo": self.demo,
                "abstracts_only": ultrafast,
            },
        )
        sources = [source for group in source_lists.values() for source in group]
        source_lookup = {s.source_id: s for s in sources}
        self.save("sources", sources)
        compared = 0
        self.progress("comparison", 0.66, "Comparing claims with earlier evidence")

        async def compare_claim(claim):
            """Compare one claim with its ranked earlier work (model calls) and return its
            ClaimAssessment with originality classification and coverage."""
            nonlocal compared
            ranked = [lookup[row.candidate_id] for row in rankings[claim.claim_id]]
            # Only passages from sources eligible as prior work are compared for originality.
            selected = {
                c.candidate_id: select_passages(
                    claim, [s for s in source_lists[c.candidate_id] if s.prior_eligible]
                )
                for c in ranked
            }
            self.save(f"comparison_inputs_{claim.claim_id}", selected)
            self.progress(
                "comparison",
                0.66 + 0.14 * compared / max(1, len(claims)),
                f"Comparing evidence for: {claim.normalized_claim}",
            )
            comparisons = await compare_candidates(
                claim,
                ranked,
                selected,
                self.model,
                self.demo,
                self.settings.comparison_batch_size,
                activity=lambda message: self.progress("comparison", 0.66, message),
            )
            self.save(f"comparisons_{claim.claim_id}", comparisons)
            coverage = coverages[claim.claim_id]
            coverage.candidates_compared = len(comparisons)
            coverage.candidates_with_evidence = sum(bool(selected[c.candidate_id]) for c in ranked)
            coverage.fulltext_documents = sum(
                any(s.kind == "full_text" for s in selected[c.candidate_id]) for c in ranked
            )
            if not self.demo:
                missing = [
                    c.candidate_id
                    for c in ranked
                    if c.candidate_id in fulltext_warnings
                    and not any(s.kind == "full_text" for s in selected[c.candidate_id])
                ]
                if missing:
                    coverage.warnings.append(
                        f"Full text unavailable or unusable for {len(missing)} selected candidates; abstract evidence retained where available."
                    )
            compared += 1
            return assess_claim(claim, comparisons, coverage, lookup, source_lookup, self.demo)

        # Candidates given to the general LLM assessment: those ranked for any claim, plus cited works.
        selected_ids = {
            r.candidate_id for group in (rankings, validity_rankings) for rows in group.values() for r in rows
        }
        provider = self.settings.resolve_provider(self.state.config.provider)
        # Optional independent general LLM assessment (report section 3), run in parallel;
        # None when the user switched it off for this analysis.
        general_task = self.launch(
            "general_llm",
            general_review(
                paper,
                self.model,
                self.store,
                self.state.run_id,
                provider,
                "demo" if self.demo else self.settings.providers()[provider]["model"],
                self.demo,
                candidates=[
                    c
                    for c in global_candidates
                    if c.candidate_id in selected_ids or c.citation_status == "cited"
                ],
                cutoff=self.state.config.cutoff,
                max_claims=1 if debug else self.settings.max_claims,
            ),
        ) if self.state.config.general_review else None
        # Relevance of every reference (report section 2), run in parallel with the comparisons.
        reference_task = self.launch(
            "references",
            review_references(
                paper,
                claims,
                global_candidates,
                self.http,
                self.model,
                self.demo,
                progress=lambda done, total: self.progress(
                    "references",
                    0.72,
                    f"Assessed relevance and citation contexts for {done}/{total} references",
                ),
                activity=lambda message: self.progress("references", 0.72, message),
                resolved=cited,
                abstracts_only=ultrafast,
            ),
        )
        assessments = await self.timed("comparison", asyncio.gather(*(compare_claim(c) for c in claims)))
        # Attach each claim's check of its own cited references (launched after claim identification).
        citation_support = await citation_support_task
        for a in assessments:
            a.citation_support = citation_support.get(a.claim.claim_id)
        methods = await methods_task if methods_task else None
        self.save("methods", methods)
        general_llm = (
            await general_task
            if general_task
            else GeneralLLMAssessment(
                status="skipped",
                provider=provider,
                model_id="demo" if self.demo else self.settings.providers()[provider]["model"],
                basis="Not requested for this analysis.",
            )
        )
        # Validity evidence per claim: all sources of its validity-ranked candidates, of any date.
        validity_sources = {
            c.claim_id: [s for row in validity_rankings[c.claim_id] for s in source_lists[row.candidate_id]]
            for c in claims
        }
        # Targeted retrieval lets falsification search for specific published passages for claims
        # the evidence above leaves unresolved; model suggestions are used only as search leads.
        if depth in {"abstract_first", "full_papers"} and not self.demo:
            self.targeted = TargetedRetriever(
                paper=paper,
                candidates=global_candidates,
                sources=source_lists,
                selected_ids={
                    c.claim_id: {
                        r.candidate_id
                        for rows in (rankings[c.claim_id], validity_rankings[c.claim_id])
                        for r in rows
                    }
                    for c in claims
                },
                http=self.http,
                store=self.store,
                pool=self.pool,
                cutoff=self.state.config.cutoff,
                local_papers=local_papers,
                excluded=self.excluded,
                limit=self.state.config.sources_per_claim or AUTO_MAX_SOURCES,
                activity=lambda message: self.progress("targeted_evidence", 0.79, message),
            )
        self.progress(
            "falsification", 0.81, "Testing claims against published evidence and recorded conditions"
        )
        reviewed_images = await self.timed(
            "falsification",
            review_claims(
                paper,
                assessments,
                validity_sources,
                self.model,
                self.store,
                self.state.run_id,
                self.pool,
                depth,
                self.demo,
                methods=methods,
                activity=lambda message: self.progress("falsification", 0.81, message),
                candidate_titles={c.candidate_id: c.title for c in global_candidates},
                targeted=self.targeted,
            ),
        )
        if general_llm.finding:
            # The independent review's own verdict is never adopted -- but where the rigorous
            # pipeline stalled without reaching one, showing its unverified take is more useful to
            # the reader than silence, as long as it stays clearly labeled as exactly that.
            for a in assessments:
                if not a.falsification or a.falsification.status != "incomplete":
                    continue
                words = meaningful_tokens(a.claim.normalized_claim)
                match = next(
                    (
                        item
                        for item in general_llm.finding.claims
                        if overlap_ratio(words, meaningful_tokens(item.claim)) >= 0.35
                    ),
                    None,
                )
                if match:
                    a.falsification.evidence_diagnostics.append(
                        f"Independent secondary opinion (unverified, not scientific evidence): "
                        f"{match.finding} — {match.evidence}"
                    )
        references = await reference_task
        sources = [source for group in source_lists.values() for source in group]
        self.save("sources", sources)
        self.save("candidates", global_candidates)
        self.save("references", references)
        self.save("assessments", assessments)
        self.progress("report", 0.98, "Building the evidence report")
        # counts: every originality class (zeros included), then falsification verdicts and statuses.
        counts = Counter(a.classification.value for a in assessments)
        counts = {label.value: counts.get(label.value, 0) for label in Classification}
        count = len(assessments)
        verdicts = Counter(
            a.falsification.finding.verdict.value
            for a in assessments
            if a.falsification and a.falsification.finding
        )
        counts.update(verdicts)
        incomplete = sum(
            a.falsification is None or a.falsification.status == "incomplete" for a in assessments
        )
        clarification = sum(
            a.falsification and a.falsification.status == "requires_clarification" for a in assessments
        )
        counts["Incomplete assessments"] = incomplete
        counts["Requires clarification"] = clarification
        completed = sum(a.falsification and a.falsification.status == "complete" for a in assessments)
        summary = f"{len(inventory.claims)} identified claims; {count} selected for detailed assessment, {completed} assessed, {clarification} require clarification, {incomplete} incomplete. "
        if inventory.unassessed:
            summary += f"{len(inventory.unassessed)} identified claims were not assessed because of the assessment limit. "
        if verdicts:
            summary += "; ".join(f"{label}: {value}" for label, value in verdicts.items()) + ". "
        summary += "Originality is assessed separately against work strictly before the chosen cutoff."
        limitations = [
            "Decision support for human reviewers; findings are provisional and do not determine acceptance or author motives.",
            "No counterevidence found applies only to the evidence examined; it does not establish truth.",
            "Proposed experiments have not been executed. Statistical claims require attention to uncertainty, test power and scope.",
            "Search and page-image coverage are bounded. Later literature informs validity, never historical priority.",
            "Reference relevance scores are uncalibrated contextual estimates, not probabilities of correctness.",
            "Potentially uncited work means no match in extracted references; check the original bibliography.",
        ]
        # Scope notes for reduced depths go first in both the summary and the limitations.
        if ultrafast and not abstract_first:
            scope_note = "Ultrafast abstracts-only assessment: claims were extracted from the manuscript and literature was searched, but assessment evidence is limited to abstracts. Full-text methods, results and figures were not reviewed. Missing abstract details are not evidence of a flaw."
            if depth == "abstract_only":
                scope_note = scope_note.replace("Ultrafast", "Abstract only", 1)
            if debug:
                scope_note = "Debug mode: at most one claim; limited test run. " + scope_note.replace(
                    "Ultrafast", "Debug", 1
                )
            summary = scope_note + " " + summary
            limitations.insert(0, scope_note)
        if abstract_first:
            scope_note = "Abstract first: manuscript context retained; external abstracts supplemented by at most two targeted published documents per unresolved claim, within a 30-second retrieval budget. Unavailable decisive passages remain unresolved."
            summary = scope_note + " " + summary
            limitations.insert(0, scope_note)
        if self.demo:
            limitations.insert(
                0, "DEMO ONLY: keyword claims and synthetic candidates; no scientific assessment performed."
            )
        limitations.extend(paper.warnings + paper.date_conflicts + self.state.warnings)
        # Incomplete reasons: the run is marked incomplete as soon as one reason is recorded. Each
        # reason names what is missing, so the reader knows which parts of the report to trust:
        # claim assessments that failed (grouped by cause), a failed study-design review, failed
        # counterevidence searches, a discarded general LLM assessment, or unassessed references.
        reasons = []
        failed = {}
        for a in assessments:
            if a.falsification is None or a.falsification.status == "incomplete":
                error = (a.falsification.error if a.falsification else None) or "no cause recorded"
                # The cause's first sentence, e.g. "Gemini HTTP 503: This model is ... high demand."
                failed.setdefault(compact(error.split(". ")[0])[:160].rstrip("."), []).append(
                    claim_name(a.claim.claim_id)
                )
        for cause, claim_labels in failed.items():
            reasons.append(f"Assessment could not complete for {', '.join(claim_labels)}: {cause}.")
        if methods is not None and methods.status == "incomplete":
            reasons.append(
                f"The methods review could not complete: {(methods.error or 'no cause recorded').rstrip('.')}."
            )
        # Only validity (counterevidence) searches count here; failed originality searches remain
        # as coverage warnings on the claim.
        unsearched = [
            claim_id
            for claim_id, c in coverages.items()
            if c.validity_queries_succeeded < c.validity_queries_attempted
        ]
        if unsearched:
            causes = dict.fromkeys(e for claim_id in unsearched for e in search_errors.get(claim_id, []))
            reasons.append(
                f"Some literature searches failed for {', '.join(map(claim_name, unsearched))}"
                + (f" ({'; '.join(list(causes)[:3])})" if causes else "")
                + "; counterevidence coverage is reduced."
            )
        if general_llm.status == "incomplete":
            reasons.append(
                "The general LLM assessment was discarded: "
                f"{(general_llm.error or 'no cause recorded').rstrip('.')}."
            )
        unassessed = [r.reference for r in references if r.score_method == "unassessed"]
        if unassessed:
            names = [f"{r.author or r.reference_id} {r.year or ''}".strip() for r in unassessed]
            reasons.append(
                f"{len(unassessed)} reference(s) could not be assessed for relevance "
                f"({', '.join(names[:6])}{', …' if len(names) > 6 else ''}): no in-text use was "
                "located or no source text was available."
            )
        # Demo runs are never complete or incomplete: they make no scientific assessment.
        status = "demo" if self.demo else ("incomplete" if reasons else "complete")
        if status == "incomplete":
            summary = "INCOMPLETE ANALYSIS. " + summary
        self.timings["total"] = round(time.monotonic() - self.started, 2)
        self.save("timings", self.timings)
        return CheckResult(
            # Reports saved by the original checker carry the legacy value "novelty_v1".
            checker="falsification_v2",
            claim_inventory=inventory,
            general_llm=general_llm,
            review_scope="abstract_first"
            if abstract_first
            else ("abstracts_only" if ultrafast else "full_review"),
            assessment_status=status,
            incomplete_reasons=reasons if status == "incomplete" else [],
            reviewed_at=utcnow(),
            model_id="demo"
            if self.demo
            else self.settings.providers()[self.settings.resolve_provider(self.state.config.provider)][
                "model"
            ],
            prompt_version=PROMPT_VERSION,
            reviewed_images=reviewed_images,
            methods=methods,
            assessments=assessments,
            candidates=global_candidates,
            sources=sources,
            summary=summary,
            counts=counts,
            limitations=list(dict.fromkeys(limitations)),
            references=references,
            timings=self.timings,
        )


async def execute_run(settings: Settings, store: Store, state: RunState, pool: Executor):
    """Run one queued analysis and save its outcome: the report on success, the run state otherwise.

    Called by api.py, cli.py and the evaluation scripts. Re-raises CancelledError so a stop request
    or server shutdown reaches the caller; other errors are recorded on the run state.
    """
    started = time.monotonic()
    state.started_at = utcnow()
    state.queue_seconds = max(0, (state.started_at - state.created_at).total_seconds())
    state.status = "running"
    # Pin the provider and model on the run config so the saved report names the model actually used.
    if state.config.mode == "live":
        state.config.provider = settings.resolve_provider(state.config.provider)
        state.config.model = state.config.model or settings.providers()[state.config.provider]["model"]
        settings = settings.with_model(state.config.provider, state.config.model)
    store.save_run(state)

    def finish():
        """Stamp the finish time and elapsed seconds on the run state."""
        state.finished_at = utcnow()
        state.elapsed_seconds = round(time.monotonic() - started, 2)
        state.updated_at = state.finished_at

    try:
        paper = store.paper(state.config.paper_id)
        checker = NoveltyChecker(
            settings.for_run(
                state.config.analysis_depth, state.config.sources_per_claim, state.config.max_claims
            ),
            store,
            state,
            pool,
        )
        result = await checker.run(paper)
        state.status, state.stage, state.progress = "completed", "completed", 1
        state.message = (
            "Report ready"
            if result.assessment_status != "incomplete"
            else "Partial report ready; some assessments could not complete"
        )
        finish()
        result.timings["total"] = state.elapsed_seconds
        store.complete_report(RunReport(schema_version="2.1", run=state, paper=paper, result=result))
    except asyncio.CancelledError:
        state.status = "interrupted"
        state.message = (
            "Stopped by user. Completed stages are retained in the audit archive."
            if state.stop_requested_at
            else "The server stopped. Saved artifacts are retained."
        )
        finish()
        store.save_run(state)
        raise
    except Exception as exc:
        log.exception("run=%s failed", state.run_id)
        state.status, state.stage = "failed", "failed"
        # Only provider and validation errors carry a message meant for users; others show their type.
        state.error = str(exc) if isinstance(exc, (ProviderError, ValueError)) else type(exc).__name__
        state.message = "Analysis stopped; completed stages remain available in the audit archive."
        finish()
        store.save_run(state)
