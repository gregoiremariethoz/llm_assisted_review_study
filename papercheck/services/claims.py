"""Turn a claim's components into scholarly search queries (no model call, no network request).

Called by pipeline.py: generate_queries for the originality search, validity_queries for counterevidence.
"""

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from ..models import Claim, SearchQuery
from ..text import normalize


def compact(text: str | None, limit=10) -> str:
    """Drop English stop words from text and keep at most `limit` words, for use as a query fragment.

    Short texts (at most `limit` words) are capped at 240 characters instead of by word count.
    """
    words = re.findall(r"[\w-]+", text or "")
    return (
        " ".join(w for w in words if w.lower() not in ENGLISH_STOP_WORDS)[:240]
        if len(words) <= limit
        else " ".join([w for w in words if w.lower() not in ENGLISH_STOP_WORDS][:limit])
    )


def generate_queries(claim: Claim) -> list[SearchQuery]:
    """Build up to six originality queries from different combinations of the claim's components.

    Each query has a strategy label; duplicates (case-insensitive) and empty queries are skipped.
    """
    c = claim.components
    options = [
        ("concept combination", f"{compact(c.object, 4)} {compact(c.task, 4)} {compact(c.domain, 3)}"),
        ("method and task", f"{compact(c.object, 5)} {compact(c.task, 5)}"),
        ("task and domain", f"{compact(c.task, 5)} {compact(c.domain, 5)}"),
        ("method and data source", f"{compact(c.object, 5)} {compact(c.data_source, 5)}"),
        ("broader terminology", " ".join(c.keywords[2:6] or c.keywords)),
        ("conceptual components", " ".join(c.keywords[:2]) or compact(c.task, 5)),
    ]
    seen = set()
    queries = []
    for strategy, value in options:
        text = normalize(value)
        if text and text.casefold() not in seen:
            seen.add(text.casefold())
            queries.append(
                SearchQuery(
                    # IDs are numbered after deduplication, so they stay consecutive (C1_Q1, C1_Q2, ...).
                    query_id=f"{claim.claim_id}_Q{len(queries) + 1}",
                    claim_id=claim.claim_id,
                    text=text[:300],
                    strategy=strategy,
                )
            )
    return queries


def validity_queries(claim: Claim) -> list[SearchQuery]:
    """Build three counterevidence queries (purpose 'validity'): the claim's topic plus a critical term.

    The pipeline sends only the first one in its fastest depth mode.
    """
    topic = compact(claim.components.object, 5) + " " + compact(claim.components.task, 3)
    return [
        SearchQuery(
            query_id=f"{claim.claim_id}_V{i}",
            claim_id=claim.claim_id,
            text=f"{topic} {term}"[:300],
            strategy=term,
            purpose="validity",
        )
        for i, term in enumerate(
            ("limitations counterexample", "replication benchmark comparison", "alternative method"), 1
        )
    ]
