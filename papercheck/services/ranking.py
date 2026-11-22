"""Merge, date-check and rank the search candidates retrieved for each claim.

Called by pipeline.py (and targeted.py for eligibility and citation status) after the OpenAlex/Crossref
searches; ranking is lexical (TF-IDF plus component overlap), with embeddings added only when available.
"""

import logging
from datetime import date

import numpy as np
from rapidfuzz.fuzz import partial_ratio, ratio
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..models import Candidate, Claim, ParsedPaper, RankedCandidate
from ..providers.scholarly import ProviderError
from ..text import canonical_title, normalize_doi, tokens

log = logging.getLogger(__name__)


def merge_candidates(candidates: list[Candidate]) -> list[Candidate]:
    """Deduplicate candidates by DOI, candidate ID or canonical title, keeping first-seen order.

    Merged records pool their retrievals, source IDs, PDF URLs and version IDs, and fill missing
    fields; the first record object is updated in place and kept.
    """
    merged = []
    by_doi = {}
    by_id = {}
    by_title = {}
    for candidate in candidates:
        title_key = canonical_title(candidate.title)
        existing = (by_doi.get(candidate.doi) if candidate.doi else None) or by_id.get(candidate.candidate_id)
        possible = by_title.get(title_key)
        # Same title is a duplicate only if the DOIs do not conflict (two works can share a title).
        if (
            not existing
            and possible
            and (not candidate.doi or not possible.doi or candidate.doi == possible.doi)
        ):
            existing = possible
        if existing:
            existing.retrievals.extend(r for r in candidate.retrievals if r not in existing.retrievals)
            existing.source_ids = list(dict.fromkeys(existing.source_ids + candidate.source_ids))
            existing.oa_pdf_urls = list(dict.fromkeys(existing.oa_pdf_urls + candidate.oa_pdf_urls))
            existing.version_ids = list(dict.fromkeys(existing.version_ids + candidate.version_ids))
            # Prefer a provider abstract over one extracted from a local PDF (that one has a provenance note).
            if candidate.abstract and (
                not existing.abstract or (existing.abstract_provenance and not candidate.abstract_provenance)
            ):
                existing.abstract = candidate.abstract
                existing.abstract_provenance = candidate.abstract_provenance
            existing.doi = existing.doi or candidate.doi
            existing.authors = existing.authors or candidate.authors
            existing.citation_count = max(existing.citation_count, candidate.citation_count)
            if candidate.publication_date:
                old, new = existing.publication_date, candidate.publication_date
                # A narrower date range replaces the old one; conflicting ranges are widened to cover both,
                # so the cutoff comparison stays conservative.
                if not old or (new.earliest >= old.earliest and new.latest <= old.latest):
                    existing.publication_date = new
                elif new.earliest < old.earliest or new.latest > old.latest:
                    existing.publication_date = old.model_copy(
                        update={
                            "earliest": min(old.earliest, new.earliest),
                            "latest": max(old.latest, new.latest),
                            "source": old.source + "; " + new.source + " (date range across records)",
                        }
                    )
            candidate = existing
        else:
            merged.append(candidate)
        if candidate.doi:
            by_doi[candidate.doi] = candidate
        by_id[candidate.candidate_id] = candidate
        by_title[title_key] = candidate
    return merged


def assess_eligibility(candidate: Candidate, paper: ParsedPaper, cutoff: date, excluded=frozenset()):
    """Set the candidate's originality eligibility in place: 'prior', 'uncertain' or 'excluded'.

    'prior' requires the latest possible publication date to fall strictly before the cutoff. The
    submitted paper itself (DOI, linked version or near-identical title) and any DOI in `excluded`
    (an evaluation run's withheld works) are excluded from both originality and validity; any other
    source may serve as validity evidence.
    """
    candidate.validity_eligible = True
    if normalize_doi(candidate.doi) in excluded:
        candidate.eligibility = "excluded"
        candidate.exclusion_reason = "Withheld from this evaluation run"
        candidate.validity_eligible = False
        return
    self_dois = {d for d in [paper.doi, *paper.related_version_ids] if d}
    equivalent_title = ratio(canonical_title(candidate.title), canonical_title(paper.title)) >= 97
    # Title equivalence is used only for titles over 25 characters; short titles collide too easily.
    if (
        candidate.doi in self_dois
        or self_dois.intersection(candidate.version_ids)
        or (len(paper.title) > 25 and equivalent_title)
    ):
        candidate.eligibility = "excluded"
        candidate.exclusion_reason = "The submitted paper or a linked version of the same work"
        candidate.validity_eligible = False
    elif candidate.publication_date is None:
        candidate.eligibility = "uncertain"
        candidate.exclusion_reason = "Publication date is unknown"
    elif candidate.publication_date.latest < cutoff:
        candidate.eligibility = "prior"
        candidate.exclusion_reason = None
    elif candidate.publication_date.earliest >= cutoff:
        candidate.eligibility = "excluded"
        candidate.exclusion_reason = "Not published strictly before the cutoff"
    else:
        candidate.eligibility = "uncertain"
        candidate.exclusion_reason = "The uncertain publication date overlaps the cutoff"


def match_citation(candidate: Candidate, paper: ParsedPaper):
    """Set whether the manuscript's bibliography cites this candidate: 'cited', 'not_found' or 'unknown'.

    Matches the DOI, or a long title (partial ratio >= 94) together with the year. 'unknown' is used
    when reference extraction was incomplete, so absence cannot be asserted.
    """
    blob = " ".join(r.raw_text for r in paper.references)
    if candidate.doi and normalize_doi(candidate.doi) in blob.lower():
        candidate.citation_status = "cited"
        candidate.citation_match = "DOI appears in the extracted reference list"
        return
    title = canonical_title(candidate.title)
    if (
        len(title) >= 25
        and candidate.year
        and str(candidate.year) in blob
        and partial_ratio(title, canonical_title(blob)) >= 94
    ):
        candidate.citation_status = "cited"
        candidate.citation_match = "Strong title match and publication year in the reference list"
        return
    candidate.citation_status = "not_found" if paper.references_complete else "unknown"
    candidate.citation_match = (
        "No matching DOI or title found in extracted references"
        if paper.references_complete
        else "Reference extraction is incomplete"
    )


async def rank_candidates(
    claim: Claim, candidates: list[Candidate], embeddings, top_k: int, embedding_limit=None
):
    """Score candidates against a claim; return (top_k RankedCandidates, whether embeddings were used).

    Score = TF-IDF similarity + claim-component overlap, plus embedding similarity when the provider
    supplies embeddings (network/model call). With `embedding_limit`, only the best lexical matches are
    embedded and ranked. Ties are broken by earlier year, then higher citation count.
    """
    if not candidates:
        return [], True
    query = " ".join(
        [
            claim.normalized_claim,
            claim.components.object,
            claim.components.task,
            claim.components.domain or "",
            *claim.components.keywords,
        ]
    )
    texts = [normalize_text(candidate) for candidate in candidates]
    try:
        tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=30000).fit_transform(
            [query, *texts]
        )
        lexical = cosine_similarity(tfidf[:1], tfidf[1:])[0]
    except ValueError:
        # TF-IDF fails when no term survives stop-word removal; rank on component overlap alone.
        lexical = np.zeros(len(candidates))
    # Bound the embedding request: keep the best lexical matches (ties by candidate ID, deterministic).
    if embedding_limit and len(candidates) > embedding_limit:
        indices = sorted(range(len(candidates)), key=lambda i: (-lexical[i], candidates[i].candidate_id))[
            :embedding_limit
        ]
        candidates = [candidates[i] for i in indices]
        texts = [texts[i] for i in indices]
        lexical = lexical[indices]
    semantic = None
    try:
        if embeddings is not None:
            vectors = await embeddings.embed([query, *texts])
            semantic = np.clip(cosine_similarity([vectors[0]], vectors[1:])[0], 0, 1)
    except (ProviderError, ValueError, TypeError) as exc:
        # Fallback is surfaced in the coverage record; it never produces fabricated vectors.
        log.warning(
            "Embedding ranking unavailable: %s",
            str(exc) if isinstance(exc, ProviderError) else type(exc).__name__,
        )
    component_texts = [
        claim.components.object,
        claim.components.task,
        claim.components.domain,
        claim.components.data_source,
        *claim.components.keywords,
    ]
    component_tokens = [tokens(value) for value in component_texts if value]
    rows = []
    for i, candidate in enumerate(candidates):
        wordset = tokens(texts[i])
        # Mean share of each claim component's words found in the candidate's title and abstract.
        overlap = sum(len(t & wordset) / max(1, len(t)) for t in component_tokens) / max(
            1, len(component_tokens)
        )
        score = (
            (0.35 * lexical[i] + 0.45 * semantic[i] + 0.20 * overlap)
            if semantic is not None
            else (0.65 * lexical[i] + 0.35 * overlap)
        )
        rows.append(
            RankedCandidate(
                candidate_id=candidate.candidate_id,
                rank=0,
                score=float(score),
                lexical=float(lexical[i]),
                semantic=float(semantic[i]) if semantic is not None else None,
                components=overlap,
            )
        )
    lookup = {c.candidate_id: c for c in candidates}
    # Ties: earlier work first (unknown year last), then more cited (capped), then ID for determinism.
    rows.sort(
        key=lambda row: (
            -row.score,
            lookup[row.candidate_id].year or 9999,
            -min(lookup[row.candidate_id].citation_count, 10000),
            row.candidate_id,
        )
    )
    for i, row in enumerate(rows, 1):
        row.rank = i
    return rows[:top_k], semantic is not None


def normalize_text(candidate: Candidate):
    """Title plus abstract, capped at 16,000 characters, as the text that is ranked."""
    return (candidate.title + "\n" + (candidate.abstract or ""))[:16000]
