"""Bounded retrieval of published passages; model suggestions are search leads only.

Used during falsification (falsification.py, via the TargetedRetriever built in pipeline.py) when a
finding lacks decisive published evidence: it searches again and fetches full text (PDF or publisher HTML).
"""

import asyncio
import hashlib
import re
import time
from collections import defaultdict
from datetime import date, timedelta
from html.parser import HTMLParser
from urllib.parse import urljoin

import httpx

from ..models import EvidenceSource, SearchQuery
from ..providers.scholarly import Crossref, OpenAlex, ProviderError
from ..text import meaningful_tokens, tokens
from .evidence import abstract_source, fetch_fulltext, matches_paper, select_passages, validate_public_url
from .math_markup import math_text
from .ranking import assess_eligibility, match_citation
from .review import reference_match

# Part of the HTML cache key: bump it when passage extraction changes so cached passages are rebuilt.
HTML_VERSION = "passages-4"


class PublishedHTML(HTMLParser):
    """Extract (section heading, paragraph text) rows from a publisher's article HTML page.

    Skips scripts, styles, navigation and footers, keeps image alt text, and transcribes MathML
    formulas with math_text. Paragraphs shorter than 40 characters are dropped.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = 0  # nesting depth inside skipped elements (script, style, nav, footer)
        self.current = []
        self.rows = []
        self.heading = "Published web text"
        self.in_heading = False
        self.math_stack = []  # open MathML elements: (tag, rendered children, attributes)

    def flush(self):
        """End the current text block: store it as the heading or as a paragraph row."""
        text = re.sub(r"\s+", " ", "".join(self.current)).strip()
        if text:
            if self.in_heading:
                self.heading = text[:200]
            elif len(text) >= 40:
                self.rows.append((self.heading, text))
        self.current = []

    def handle_starttag(self, tag, attrs):
        """Open a block, heading or MathML element (HTMLParser callback)."""
        if not self.skip and (tag == "math" or self.math_stack):
            self.math_stack.append((tag, [], dict(attrs)))
            return
        attributes = dict(attrs)
        # Some publishers mark headings as <div class="h2"> rather than <h2>.
        heading_div = tag == "div" and any(
            c in {"h1", "h2", "h3", "h4"} for c in attributes.get("class", "").split()
        )
        if tag in {"script", "style", "nav", "footer"}:
            self.skip += 1
        if self.skip:
            return
        if tag in {"p", "div", "li", "section", "article", "h1", "h2", "h3", "h4", "tr"}:
            self.flush()
        if tag in {"h1", "h2", "h3", "h4"} or heading_div:
            self.in_heading = True
        if tag == "img":
            attributes = dict(attrs)
            self.current.append(" " + (attributes.get("alt") or attributes.get("title") or "") + " ")
        if tag in {"br", "td", "th"}:
            self.current.append(" ")

    def handle_endtag(self, tag):
        """Close an element; a closed MathML element is rendered and passed to its parent."""
        if self.math_stack:
            name, children, attributes = self.math_stack.pop()
            value = math_text(name, children, attributes)
            if self.math_stack:
                self.math_stack[-1][1].append(value)
            else:
                self.current.append(" " + value + " ")
            return
        if tag in {"script", "style", "nav", "footer"}:
            self.skip = max(0, self.skip - 1)
            return
        if self.skip:
            return
        if tag in {"p", "div", "li", "section", "article", "h1", "h2", "h3", "h4", "tr"}:
            self.flush()
        if tag in {"h1", "h2", "h3", "h4", "div"}:
            self.in_heading = False

    def handle_data(self, data):
        """Collect text, either into the current MathML element or into the current block."""
        if self.math_stack:
            if data.strip():
                self.math_stack[-1][1].append(data)
        elif not self.skip:
            self.current.append(data)


async def fetch_html(candidate, url, http, store):
    """Fetch a publisher landing page (network request) and return its paragraphs as evidence sources.

    The page must mention the DOI or share at least 60% of the title's significant words. HTML sources
    are never prior-eligible (live version date unknown): validity evidence only. Results are cached
    under 'published_html' and recorded in the HTTP audit. Redirects are re-validated (at most 3).
    """
    key = HTML_VERSION + ":" + url
    cached = store.cache_get("published_html", key)
    if cached:
        # The cache is keyed by URL; re-label the cached sources for the candidate asking now.
        restored = [EvidenceSource.model_validate(s) for s in cached]
        for source in restored:
            source.source_id = source.source_id.replace(
                source.candidate_id + "_", candidate.candidate_id + "_", 1
            )
            source.candidate_id = candidate.candidate_id
        return restored
    original_url = url
    async with httpx.AsyncClient(timeout=10, trust_env=False, follow_redirects=False) as client:
        for _ in range(4):
            await validate_public_url(url)
            async with client.stream("GET", url, headers={"User-Agent": "PaperChecker/0.1"}) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers.get("location", ""))
                    continue
                response.raise_for_status()
                data = bytearray()
                async for block in response.aiter_bytes():
                    data.extend(block)
                    if len(data) > 5_000_000:  # 5 MB cap per page
                        raise ProviderError("Published HTML exceeded the download size budget.")
                if "html" not in response.headers.get("content-type", "").lower():
                    raise ProviderError("Published link did not return HTML.")
                html = bytes(data).decode(response.encoding or "utf-8", errors="replace")
                parser = PublishedHTML()
                parser.feed(html)
                parser.flush()
                text = " ".join(t for _, t in parser.rows)
                significant = tokens(candidate.title) - tokens(
                    "the a an of in on and for to with from technical note"
                )
                title_match = bool(significant) and len(significant & tokens(text)) / len(significant) >= 0.6
                if not ((candidate.doi and candidate.doi.lower() in html.lower()) or title_match):
                    raise ProviderError("Published page could not be matched to the source title or DOI.")
                digest = hashlib.sha256(bytes(data)).hexdigest()
                sources = [
                    EvidenceSource(
                        source_id=f"{candidate.candidate_id}_html_{digest[:10]}_{i}",
                        candidate_id=candidate.candidate_id,
                        kind="full_text",
                        text=part,
                        url=url,
                        prior_eligible=False,
                        date_status="uncertain",
                        version_note=f"Published HTML, section: {section}. Retrieved by direct URL; live version date unverified; validity evidence only. MathML is transcribed with explicit grouping.",
                    )
                    for i, (section, part) in enumerate(parser.rows)
                    if len(part) >= 40
                ]
                # No fictional PDF page numbers. The section and exact text remain in the audit.
                store.cache_put("published_html", key, sources)
                http.record(
                    {
                        "targeted_html": original_url,
                        "final_url": url,
                        "sha256": digest,
                        "candidate_id": candidate.candidate_id,
                        "sources": sources,
                    }
                )
                return sources
    raise ProviderError("Too many published HTML redirects.")


class TargetedRetriever:
    """Per-run helper that fetches decisive published passages for a claim during falsification.

    Budgets per claim: at most two documents attempted, `seconds` of retrieval time, and `limit`
    distinct sources overall (shared with the claim's other selected sources). At most two retrievals
    run at once, each document is fetched once per run, and failures are not retried.
    """

    def __init__(
        self,
        *,
        paper,
        candidates,
        sources,
        selected_ids,
        http,
        store,
        pool,
        cutoff,
        local_papers=(),
        excluded=frozenset(),
        limit=6,
        activity=None,
        seconds=30,
    ):
        self.paper, self.candidates, self.sources = paper, candidates, sources
        self.selected_ids = selected_ids
        self.http, self.store, self.pool, self.cutoff = http, store, pool, cutoff
        self.local_papers, self.limit, self.activity = local_papers, limit, activity
        self.excluded = excluded  # DOIs withheld from an evaluation run
        self.seconds = seconds
        self.slots = asyncio.Semaphore(2)  # concurrent retrievals across claims
        self.attempted = defaultdict(set)  # claim ID -> candidate IDs attempted for it
        self.spent = defaultdict(float)  # claim ID -> retrieval seconds used
        self.records = defaultdict(list)  # claim ID -> audit records shown in the report
        self.tasks = {}  # candidate ID -> shared document-fetch task
        self.failed = set()  # candidate IDs with no retrievable text in this run
        self.waiters = defaultdict(int)  # candidate ID -> claims currently awaiting its task
        self.recovered = defaultdict(list)  # claim ID -> passages retrieved so far (kept on deadline)
        self.searched = set()  # claim IDs that already had their extra search

    async def document(self, candidate):
        """Return (full-text sources, problems) for a candidate, sharing one fetch across claims.

        The fetch is cancelled, and the candidate marked failed, once no claim is waiting for it.
        """
        cid = candidate.candidate_id
        if cid in self.failed:
            return [], ["Previously unavailable in this run; no repeated retrieval."]
        existing = [s for s in self.sources.get(cid, []) if s.kind == "full_text"]
        if existing:
            return existing, []
        if cid not in self.tasks:
            self.tasks[cid] = asyncio.create_task(self._document(candidate))
        self.waiters[cid] += 1
        try:
            # shield: one claim hitting its deadline must not cancel a fetch another claim awaits.
            return await asyncio.shield(self.tasks[cid])
        finally:
            self.waiters[cid] -= 1
            if not self.waiters[cid] and not self.tasks[cid].done():
                self.tasks[cid].cancel()
                await asyncio.gather(self.tasks[cid], return_exceptions=True)
                self.failed.add(cid)

    async def _document(self, candidate):
        """Try a PDF (local or one open-access link), then the landing-page HTML; 12 s deadline each."""
        # Limit the document to one PDF URL and one distinct landing-page attempt.
        candidate = candidate.model_copy(update={"oa_pdf_urls": candidate.oa_pdf_urls[:1]})
        problems = []
        try:
            sources, problems = await asyncio.wait_for(
                fetch_fulltext(
                    candidate,
                    self.http,
                    self.store,
                    self.pool,
                    self.cutoff,
                    # Later versions are acceptable: targeted text serves validity, not priority.
                    allow_later=True,
                    local_papers=self.local_papers,
                ),
                12,
            )
            if sources:
                return sources, problems
        except (TimeoutError, ProviderError, httpx.HTTPError, ValueError) as exc:
            problems.append(str(exc) or "PDF retrieval deadline reached.")
        if candidate.url and candidate.url not in candidate.oa_pdf_urls:
            try:
                sources = await asyncio.wait_for(
                    fetch_html(candidate, candidate.url, self.http, self.store), 12
                )
                if sources:
                    return sources, problems
            except (TimeoutError, ProviderError, httpx.HTTPError, ValueError) as exc:
                problems.append(str(exc) or "HTML retrieval deadline reached.")
        self.failed.add(candidate.candidate_id)
        return [], problems

    async def retrieve(self, claim, reason, lead_ids=()):
        """Return new published passages for a claim, within its document and time budgets.

        `reason` (the finding's rationale) is recorded in the audit; `lead_ids` are candidate IDs to
        prioritise. On deadline, passages already retrieved are still returned.
        """
        cid = claim.claim_id
        if len(self.attempted[cid]) >= 2 or self.spent[cid] >= self.seconds:
            return []
        async with self.slots:
            started = time.monotonic()
            try:
                async with asyncio.timeout(max(0.01, self.seconds - self.spent[cid])):
                    return await self._retrieve(claim, reason, lead_ids)
            except TimeoutError:
                self.records[cid].append(
                    {
                        "fallback_used": True,
                        "status": "deadline",
                        "reason": reason,
                        "detail": f"{self.seconds:g}-second per-claim retrieval deadline reached.",
                    }
                )
                return list(self.recovered[cid])
            finally:
                self.spent[cid] += time.monotonic() - started

    async def _retrieve(self, claim, reason, lead_ids):
        """Search once more for the claim, rank candidates and fetch text for up to two of them."""
        cid = claim.claim_id
        # Stop words removed: raw tokens let a shared "the"/"model"/"data" satisfy the overlap
        # gate below even for an off-topic candidate, spending a scarce fallback attempt on it.
        query = meaningful_tokens(claim.normalized_claim + " " + " ".join(claim.components.keywords))
        index = next((i for i, c in enumerate(self.paper.chunks) if c.chunk_id == claim.chunk_id), None)
        # References cited by number ('[12]') in the claim's chunk or the next two are "anchored":
        # the manuscript itself points to them, so they are ranked first.
        adjacent = (
            " ".join(c.text for c in self.paper.chunks[index : index + 3])
            if index is not None
            else claim.verbatim_text
        )
        labels = set(re.findall(r"\[(\d+)\]", adjacent))
        anchored_refs = [
            r for i, r in enumerate(self.paper.references, 1) if (r.label or str(i)).strip("[] .") in labels
        ]

        def anchored(c):
            """True if candidate c is one of the references cited next to the claim."""
            return any(
                reference_match(r, c)
                or (bool(c.url) and c.url in r.raw_text)
                or "manuscript_reference:" + r.reference_id in c.source_ids
                for r in anchored_refs
            )

        # One extra OpenAlex + Crossref search per claim (6 s each, no date limit); new results join
        # the run's candidates as validity evidence.
        if cid not in self.searched:
            self.searched.add(cid)
            focused = " ".join(claim.components.keywords[:6]) + " definition counterexample"
            request = SearchQuery(
                query_id=cid + "_targeted",
                claim_id=cid,
                text=focused,
                strategy="targeted_published_evidence",
                purpose="validity",
            )

            async def search(provider):
                """Run the targeted query on one provider; errors and timeouts give no results."""
                try:
                    return await asyncio.wait_for(
                        provider.search(request, date.today() + timedelta(days=1)), 6
                    )
                except (ProviderError, TimeoutError):
                    return []

            groups = await asyncio.gather(search(OpenAlex(self.http)), search(Crossref(self.http)))
            known = {c.candidate_id for c in self.candidates}
            for group in groups:
                for candidate in group:
                    if candidate.candidate_id not in known:
                        assess_eligibility(candidate, self.paper, self.cutoff, self.excluded)
                        match_citation(candidate, self.paper)
                        self.candidates.append(candidate)
                        self.sources[candidate.candidate_id] = abstract_source(candidate)
                        known.add(candidate.candidate_id)

        def rank(c):
            """Sort key: anchored, model lead, term overlap (title-length normalised), cited, local PDF."""
            overlap = len(query & meaningful_tokens(c.title + " " + (c.abstract or "")))
            return (
                anchored(c),
                c.candidate_id in lead_ids,
                overlap / max(1, len(meaningful_tokens(c.title)) ** 0.5),
                c.citation_status == "cited",
                any(matches_paper(c, p) for p in self.local_papers),
            )

        # Eligible: validity evidence, not the manuscript itself, already published, and on topic
        # (2+ shared content words) unless anchored or suggested as a lead.
        candidates = sorted(
            (
                c
                for c in self.candidates
                if c.validity_eligible
                and not matches_paper(c, self.paper)
                and (not c.publication_date or c.publication_date.earliest <= date.today())
                and (
                    len(query & meaningful_tokens(c.title + " " + (c.abstract or ""))) >= 2
                    or c.candidate_id in lead_ids
                    or anchored(c)
                )
            ),
            key=rank,
            reverse=True,
        )
        added = []
        for candidate in candidates:
            if len(self.attempted[cid]) >= 2:
                break
            source_id = candidate.candidate_id
            if source_id in self.attempted[cid] or source_id in self.failed:
                continue
            if source_id not in self.selected_ids[cid] and len(self.selected_ids[cid]) >= self.limit:
                continue
            # A distinct assessed document consumes one source slot, even on retrieval failure.
            self.selected_ids[cid].add(source_id)
            self.attempted[cid].add(source_id)
            if self.activity:
                self.activity(f"Targeted published evidence for {claim.normalized_claim}: {candidate.title}")
            sources, problems = await self.document(candidate)
            chosen = select_passages(claim, sources, 6)
            known = {s.source_id for s in self.sources.setdefault(source_id, [])}
            self.sources[source_id].extend(s for s in chosen if s.source_id not in known)
            added.extend(chosen)
            self.recovered[cid].extend(chosen)
            self.records[cid].append(
                {
                    "fallback_used": True,
                    "candidate_id": source_id,
                    "source_title": candidate.title,
                    "url": candidate.url,
                    "reason": reason,
                    "status": "retrieved" if chosen else "unavailable",
                    "method": "local_pdf"
                    if any(matches_paper(candidate, p) for p in self.local_papers)
                    else "accessible_published_text",
                    "passages": [
                        {
                            "source_id": s.source_id,
                            "page": s.location.page if s.location else None,
                            "section": s.location.section if s.location else s.version_note,
                            "quotation": s.text,
                            "url": s.url,
                            "prior_eligible": s.prior_eligible,
                        }
                        for s in chosen
                    ],
                    "warnings": problems,
                }
            )
        return added

    async def close(self):
        """Cancel any document fetches still running at the end of the run."""
        for task in self.tasks.values():
            if not task.done():
                task.cancel()
        await asyncio.gather(*self.tasks.values(), return_exceptions=True)
