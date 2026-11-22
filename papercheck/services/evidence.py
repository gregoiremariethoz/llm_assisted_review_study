"""Turn candidate works into evidence sources: abstracts, local PDFs and downloaded open-access full texts.

Called by pipeline.py, targeted.py and falsification.py; downloads and parsed PDFs are cached in the store,
and select_passages picks the full-text passages that are sent to the model for a claim.
"""

import asyncio
import ipaddress
import re
import socket
from concurrent.futures import Executor
from datetime import date
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit

import httpx
from rapidfuzz.fuzz import ratio
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..models import Candidate, Claim, EvidenceSource, ParsedPaper
from ..parser import PARSER_VERSION, parse_pdf
from ..providers.scholarly import AuditedHTTP, ProviderError
from ..storage import Store
from ..text import canonical_title


async def validate_public_url(url: str):
    """Raise ProviderError unless url is anonymous HTTP(S) on a standard port and resolves to public IPs.

    Guards against server-side request forgery: links come from third-party metadata, so a download
    must never reach localhost or a private network. Performs a DNS lookup.
    """
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password:
        raise ProviderError("The full-text URL is not an anonymous HTTP(S) URL")
    if parts.port and parts.port not in {80, 443}:
        raise ProviderError("Nonstandard full-text URL port")
    try:
        addresses = await asyncio.to_thread(
            socket.getaddrinfo, parts.hostname, parts.port or 443, 0, socket.SOCK_STREAM
        )
    except socket.gaierror as exc:
        raise ProviderError("Full-text host could not be resolved") from exc
    if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
        raise ProviderError("Full-text URLs must resolve to public Internet addresses")


async def download_pdf(url: str, max_bytes: int, timeout: float) -> tuple[bytes, str]:
    """Download a PDF (network request); return its bytes and the final URL after redirects.

    Redirects are followed manually (at most 3) so every hop is re-validated as a public URL.
    Raises ProviderError if the body exceeds max_bytes or is not a PDF.
    """
    async with httpx.AsyncClient(
        timeout=timeout, follow_redirects=False, trust_env=False, headers={"User-Agent": "PaperCheck/0.1"}
    ) as client:
        for _ in range(4):
            await validate_public_url(url)
            async with client.stream("GET", url) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers.get("location", ""))
                    continue
                response.raise_for_status()
                content = bytearray()
                async for chunk in response.aiter_bytes():
                    content.extend(chunk)
                    if len(content) > max_bytes:
                        raise ProviderError("Prior-paper PDF exceeds the download size limit")
                if not content.startswith(b"%PDF-"):
                    raise ProviderError("The full-text link did not return a PDF")
                return bytes(content), url
    raise ProviderError("Too many full-text redirects")


def abstract_source(candidate: Candidate) -> list[EvidenceSource]:
    """Wrap a candidate's abstract as a single evidence source (source ID '<candidate>_abstract')."""
    if not candidate.abstract:
        return []
    return [
        EvidenceSource(
            source_id=f"{candidate.candidate_id}_abstract",
            candidate_id=candidate.candidate_id,
            kind="abstract",
            text=candidate.abstract,
            url=candidate.url,
            version_note=candidate.abstract_provenance
            or "Abstract supplied by bibliographic metadata; no archived version verification.",
        )
    ]


def local_catalog(root: str, folder: str, max_pages: int) -> list[ParsedPaper]:
    """Index supplied project papers once by content; original files are never modified.

    Returns parsed papers from the store's saved manuscripts plus every PDF in `folder` (files over
    30 MB are skipped). PDFs are copied into the store by content hash and parses are cached.
    """
    store = Store(Path(root))
    from ..dates import reconcile_dates

    # Previously uploaded manuscripts whose PDF is still stored.
    papers = {}
    for path in (store.root / "papers").glob("*.json"):
        try:
            paper = ParsedPaper.model_validate_json(path.read_text("utf-8"))
            if store.document_path(paper.sha256).exists():
                papers[paper.sha256] = reconcile_dates(paper)
        except (ValueError, OSError):
            continue
    for path in sorted(Path(folder).glob("*.pdf")):
        try:
            content = path.read_bytes()
            if len(content) > 30 * 1024 * 1024:
                continue
            digest = store.save_document(content)
            if digest in papers:
                continue
            # Cache key includes the parser version and page limit, so a parser change forces a re-parse.
            cached = store.cache_get("local_papers", f"{PARSER_VERSION}:{max_pages}:{digest}")
            paper = (
                ParsedPaper.model_validate(cached) if cached else parse_pdf(str(path), path.name, max_pages)
            )
            store.cache_put("local_papers", f"{PARSER_VERSION}:{max_pages}:{digest}", paper)
            papers[digest] = reconcile_dates(paper)
        except (ValueError, OSError):
            continue
    return list(papers.values())


def is_declared_test_document(paper):
    """True if the first two pages declare the PDF a deliberately false test document.

    Such local papers are excluded so fabricated test content is never used as evidence.
    """
    front =" ".join(c.text for c in paper.chunks if c.location.page <= 2)
    return bool(
        re.search(
            r"TEST DOCUMENT.{0,240}(?:not a research publication|deliberately (?:false|inaccurate))",
            front,
            re.I,
        )
    )


def matches_paper(candidate, paper):
    """True if a parsed PDF is the candidate: same DOI when both have one, else title similarity >= 92."""
    if paper.doi and candidate.doi:
        return paper.doi == candidate.doi
    return ratio(canonical_title(paper.title), canonical_title(candidate.title)) >= 92


def local_sources(candidate, paper, cutoff):
    """Split a locally supplied PDF's body text into full-text evidence sources of up to 3500 characters.

    Passages are prior-eligible only if the candidate is 'prior' and no date found in the PDF falls on
    or after the cutoff; fragments under 40 characters are dropped.
    """
    prior =candidate.eligibility == "prior" and not any(d.latest >= cutoff for d in paper.dates)
    verified = bool(paper.dates)
    return [
        EvidenceSource(
            source_id=f"{candidate.candidate_id}_{chunk.chunk_id}_{start}",
            candidate_id=candidate.candidate_id,
            kind="full_text",
            text=chunk.text[start : start + 3500],
            url=candidate.url,
            document_id=paper.sha256,
            location=chunk.location.model_copy(
                update={"start": start, "end": min(start + 3500, len(chunk.text))}
            ),
            date_status="verified" if verified else "metadata_only",
            prior_eligible=prior,
            version_note="Locally supplied PDF matched by DOI/title; "
            + ("public date found in PDF." if verified else "PDF version date not independently verified."),
        )
        for chunk in paper.chunks
        if chunk.role == "body" and chunk.location.section not in {"References", "Acknowledgments"}
        for start in range(0, len(chunk.text), 3500)
        if len(chunk.text[start : start + 3500]) >= 40
    ]


async def fetch_fulltext(
    candidate: Candidate,
    http: AuditedHTTP,
    store: Store,
    pool: Executor,
    cutoff: date,
    allow_later=False,
    local_papers=None,
):
    """Return (full-text evidence sources, warnings) for a candidate, or ([], warnings) if none usable.

    Prefers a matching local PDF; otherwise tries up to three open-access PDF links (from the record and
    Unpaywall). Downloads and parses are cached ('fulltext', 'parsed_documents'); every attempt is
    recorded in the HTTP audit. Unless allow_later, a PDF dated on or after the cutoff is rejected.
    """
    warnings = []
    local = next((p for p in local_papers or [] if matches_paper(candidate, p)), None)
    if local:
        sources = local_sources(candidate, local, cutoff)
        # A local PDF dated after the cutoff cannot serve as prior evidence; fall back to online copies.
        if allow_later or all(s.prior_eligible for s in sources):
            http.record({"fulltext_candidate": candidate.candidate_id, "local_document": local.sha256})
            return sources, []
        warnings.append("Local PDF version is not strictly before the cutoff.")
    urls = list(candidate.oa_pdf_urls)
    if candidate.doi and http.settings.unpaywall_email:
        try:
            response, _ = await http.get(
                "https://api.unpaywall.org/v2/" + quote(candidate.doi, safe=""),
                {"email": http.settings.unpaywall_email},
            )
            urls.extend(
                loc["url_for_pdf"] for loc in response.get("oa_locations", []) if loc.get("url_for_pdf")
            )
        except ProviderError as exc:
            warnings.append(str(exc))
    if not urls:
        return [], ["No direct open-access PDF link was available."]
    for url in list(dict.fromkeys(urls))[:3]:
        try:
            # Download cache keyed by URL; reused only if the stored PDF file still exists.
            cached = store.cache_get("fulltext", url)
            if cached and store.document_path(cached["document_id"]).exists():
                document_id, final_url = cached["document_id"], cached["final_url"]
            else:
                content, final_url = await download_pdf(
                    url, http.settings.max_pdf_mb * 1024 * 1024, http.settings.request_timeout
                )
                document_id = store.save_document(content)
                store.cache_put("fulltext", url, {"document_id": document_id, "final_url": final_url})
            parse_key = f"{PARSER_VERSION}:{http.settings.max_pdf_pages}:{document_id}"
            parsed = store.cache_get("parsed_documents", parse_key)
            if parsed:
                paper = ParsedPaper.model_validate(parsed)
            else:
                paper = await asyncio.get_running_loop().run_in_executor(
                    pool,
                    parse_pdf,
                    str(store.document_path(document_id)),
                    f"{candidate.candidate_id}.pdf",
                    http.settings.max_pdf_pages,
                )
                store.cache_put("parsed_documents", parse_key, paper)
            # Open-access links sometimes lead to a different paper; such a PDF is never used.
            if not matches_paper(candidate, paper):
                raise ProviderError("Downloaded PDF could not be matched to the candidate paper")
            if not allow_later and any(d.latest >= cutoff for d in paper.dates):
                raise ProviderError(
                    "The PDF records publication on or after the cutoff; this version cannot be used as prior evidence"
                )
            # 'verified' only when the PDF itself carries dates, all before the cutoff.
            date_status = (
                "verified" if paper.dates and all(d.latest < cutoff for d in paper.dates) else "metadata_only"
            )
            version_note = (
                "Public date present in the PDF and strictly before the cutoff."
                if date_status == "verified"
                else "Publication date inherited from metadata; the precise PDF version date could not be independently verified."
            )
            sources = []
            for chunk in paper.chunks:
                if chunk.role != "body" or chunk.location.section in {"References", "Acknowledgments"}:
                    continue
                # Bounded passages keep comparisons and embedding inputs manageable.
                for start in range(0, len(chunk.text), 3500):
                    text = chunk.text[start : start + 3500]
                    if len(text) < 40:
                        continue
                    sources.append(
                        EvidenceSource(
                            source_id=f"{candidate.candidate_id}_{chunk.chunk_id}_{start}",
                            candidate_id=candidate.candidate_id,
                            kind="full_text",
                            text=text,
                            url=final_url,
                            document_id=document_id,
                            location=chunk.location.model_copy(
                                update={"start": start, "end": start + len(text)}
                            ),
                            version_note=version_note,
                            date_status=date_status,
                            prior_eligible=candidate.eligibility == "prior"
                            and not any(d.latest >= cutoff for d in paper.dates),
                        )
                    )
            http.record(
                {
                    "fulltext_candidate": candidate.candidate_id,
                    "url": final_url,
                    "document_id": document_id,
                    "date_status": date_status,
                    "sources": [s.model_dump(mode="json") for s in sources],
                }
            )
            return sources, warnings + paper.warnings
        except (ProviderError, httpx.HTTPError, ValueError) as exc:
            # Record the failure and try the next link.
            message =str(exc) if isinstance(exc, (ProviderError, ValueError)) else type(exc).__name__
            warnings.append(message)
            http.record({"fulltext_candidate": candidate.candidate_id, "url": url, "error": message})
    return [], warnings


def select_passages(claim: Claim, sources: list[EvidenceSource], limit: int = 8) -> list[EvidenceSource]:
    """Return all abstract sources plus up to `limit` full-text passages most similar to the claim (TF-IDF).

    Neighbouring passages holding equations or definitions are kept with a selected passage. If TF-IDF
    fails (no usable terms), the first `limit` passages are used.
    """
    abstracts =[s for s in sources if s.kind == "abstract"]
    fulltext = [s for s in sources if s.kind == "full_text"]
    if not fulltext:
        return abstracts
    try:
        vectors = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(
            [claim.normalized_claim + " " + " ".join(claim.components.keywords), *[s.text for s in fulltext]]
        )
        scores = cosine_similarity(vectors[:1], vectors[1:])[0]
        ranked = sorted(zip(fulltext, scores, strict=True), key=lambda p: -p[1])
        chosen = []
        positions = {source.source_id: i for i, source in enumerate(fulltext)}
        # Displayed equations often occupy a separate block with little lexical overlap.
        # Keep adjacent equations/definitions with their relevant explanatory paragraph.
        for source, _ in ranked:
            if len(chosen) >= limit:
                break
            if source not in chosen:
                chosen.append(source)
            index = positions[source.source_id]
            for neighbor_index in (index - 1, index + 1):
                if len(chosen) >= limit or not 0 <= neighbor_index < len(fulltext):
                    continue
                neighbor = fulltext[neighbor_index]
                nearby = (
                    not (source.location and neighbor.location)
                    or abs(source.location.page - neighbor.location.page) <= 1
                )
                if (
                    neighbor.candidate_id == source.candidate_id
                    and nearby
                    and neighbor not in chosen
                    and (
                        re.search(r"[=<>]|\\(?:frac|sum|sqrt)|\b(?:defined|definition)\b", neighbor.text)
                        or re.search(r"[=<>]|\\(?:frac|sum|sqrt)", source.text)
                    )
                ):
                    chosen.append(neighbor)
    except ValueError:
        chosen = fulltext[:limit]
    return abstracts + chosen


def model_source(source):
    """Only what the model needs to judge and quote a passage; the full record stays in the report."""
    row = {"source_id": source.source_id, "kind": source.kind, "text": source.text}
    if source.location:
        row.update(page=source.location.page, section=source.location.section)
    return row
