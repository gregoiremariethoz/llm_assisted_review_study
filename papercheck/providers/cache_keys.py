"""Stable cache keys for model requests, used by the Gemini, OpenAI and Anthropic providers.

Timing fields are dropped and unordered lists sorted, so the same scientific inputs give the same key;
the review date is part of the key so cached answers do not carry over to another day.
"""

import json
from datetime import date

# Timestamps and durations that change between otherwise identical requests.
VOLATILE = {
    "retrieved_at",
    "fetched_at",
    "started_at",
    "finished_at",
    "elapsed_seconds",
    "queue_seconds",
    "request_seconds",
}
# List fields whose order carries no meaning (e.g. search results), sorted before hashing.
UNORDERED = {"external_sources", "candidates", "sources", "retrievals", "scholarly_search_results"}


def canonical(value, field=None):
    """Return `value` with dict keys sorted, VOLATILE keys removed and UNORDERED lists sorted.

    `field` is the name of the dict key that holds `value`, used to recognise UNORDERED lists.
    """
    if isinstance(value, dict):
        return {k: canonical(v, k) for k, v in sorted(value.items()) if k not in VOLATILE}
    if isinstance(value, list):
        items = [canonical(v) for v in value]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True)) if field in UNORDERED else items
    return value


def model_cache_key(request):
    """Return the JSON string used as the store's cache key for one model request.

    Bump cache_version to invalidate all earlier cached answers.
    """
    return json.dumps(
        {"cache_version": 2, "review_date": date.today().isoformat(), "request": canonical(request)},
        sort_keys=True,
        ensure_ascii=False,
    )
