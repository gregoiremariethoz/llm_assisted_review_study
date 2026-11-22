"""Catalogue of Gemini text models with a documented free tier, for the Settings model picker.

Used by the API (api.py); can optionally ask Google which of these models the saved key can use.
"""

import asyncio
import hashlib

import httpx

PRICING_URL = "https://ai.google.dev/gemini-api/docs/pricing"
MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
PRICING_CHECKED = "2026-09-18"
# Explicit Standard free-tier input AND output pricing; exclude image/audio
# generation, mutable aliases and paid-only models. Availability is separate.
#
# The account-availability check below (GeminiCatalog.get(refresh=True)) only confirms that
# models.list still enumerates a model with generateContent support; it does not catch a
# model that Google has cut off for "new" accounts/projects specifically. gemini-2.5-flash-lite
# still appeared in that listing on 2026-09-18 but returned a live HTTP 404 ("no longer
# available to new users; use models/gemini-3.5-flash-lite") on an actual generation request,
# so it is removed here rather than left for the listing check to (falsely) vouch for.
FREE_TIER_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
)


class GeminiCatalog:
    """Returns the free-tier model list, remembering the last account-checked result per API key."""

    def __init__(self):
        self.lock = asyncio.Lock()
        self.saved = None
        self.key_hash = None

    async def get(self, api_key="", refresh=False):
        """Return the catalogue dict (see result()).

        Without `refresh`, returns the last checked list for this key if any, else the unchecked list.
        With `refresh`, calls the Gemini models endpoint (HTTP) and keeps only listed free-tier models.
        """
        # Only a hash of the key is kept, to tell whether the saved result belongs to the current key.
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()
        async with self.lock:
            if not refresh:
                if self.saved and self.key_hash == key_hash:
                    return self.saved
                return self.result(FREE_TIER_MODELS, False)
            if not api_key:
                raise ValueError("Save a Gemini API key before checking account model availability.")
            available = set()
            page_token = None
            try:
                async with httpx.AsyncClient(timeout=20) as client:
                    # Follow pagination for at most 10 pages; running out of pages counts as a failure.
                    for _ in range(10):
                        params = {"pageSize": 1000}
                        if page_token:
                            params["pageToken"] = page_token
                        response = await client.get(
                            MODELS_URL, params=params, headers={"x-goog-api-key": api_key}
                        )
                        response.raise_for_status()
                        data = response.json()
                        available.update(
                            m["name"].removeprefix("models/")
                            for m in data.get("models", [])
                            if "generateContent" in m.get("supportedGenerationMethods", [])
                        )
                        page_token = data.get("nextPageToken")
                        if not page_token:
                            break
                    else:
                        raise ValueError("Incomplete model catalogue")
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                raise RuntimeError(
                    "Gemini model availability could not be checked. Check the key and connection, then retry."
                ) from None
            self.saved = self.result([m for m in FREE_TIER_MODELS if m in available], True)
            self.key_hash = key_hash
            return self.saved

    @staticmethod
    def result(models, checked):
        """Build the response dict: model ids, pricing source and date, and the availability-check flag."""
        return {
            "models": [{"id": m, "name": m} for m in models],
            "source": PRICING_URL,
            "pricing_checked_at": PRICING_CHECKED,
            "availability_checked": checked,
            "notice": "These models offer a free tier. Your project's billing tier and remaining quota determine charges and availability.",
        }
