"""Anthropic provider: structured JSON through the native Messages API (plain httpx, no SDK).

Created by factory.create_model. Answers are validated locally against the pydantic schema, cached,
and saved as audit artifacts that never contain the API key. There is no embedding endpoint.
"""

import asyncio
import json

import httpx
from pydantic import BaseModel

from ..models import utcnow
from .cache_keys import model_cache_key
from .openai_provider import EVIDENCE_RULES, PROMPT_VERSION
from .scholarly import ProviderError


def api_schema(schema):
    """Return a copy of a JSON schema without numeric/length bounds and defaults.

    Anthropic does not enforce these keywords, so they are removed for the API and checked afterwards
    by pydantic validation. openai_provider reuses it for Mistral's strict json_schema mode.
    """
    if isinstance(schema, list):
        return [api_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    # Array bounds are rejected too (minItems other than 0 or 1, and any maxItems), as is prefixItems,
    # which pydantic emits for tuple fields: such a tuple becomes a plain array of its first item type.
    if "prefixItems" in schema:
        schema = {**schema, "items": schema["prefixItems"][0]}
        del schema["prefixItems"]
    return {
        key: api_schema(value)
        for key, value in schema.items()
        if key not in {"minimum", "maximum", "minLength", "maxLength", "default", "minItems", "maxItems"}
    }


class AnthropicProvider:
    """Anthropic client for one run; `sequence` numbers the audit artifacts of its model calls."""

    supports_vision = True

    def __init__(self, settings, store, run_id):
        self.settings, self.store, self.run_id = settings, store, run_id
        self.sequence = 0
        self.client = httpx.AsyncClient(
            timeout=120, headers={"x-api-key": settings.anthropic_api_key, "anthropic-version": "2023-06-01"}
        )

    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()

    async def embed(self, texts):
        """Always raises ProviderError; callers then fall back to local lexical ranking."""
        raise ProviderError("Anthropic has no native embedding endpoint; local lexical ranking is used.")

    async def _post(self, body):
        """POST one Messages request, retrying up to 3 times on network errors and on 429/5xx/529.

        Waits 1 s, then 2 s, between attempts; other HTTP errors are raised at once.
        """
        for attempt in range(3):
            try:
                response = await self.client.post("https://api.anthropic.com/v1/messages", json=body)
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as exc:
                if attempt == 2 or exc.response.status_code not in {429, 500, 502, 503, 504, 529}:
                    raise
            except httpx.TransportError:
                if attempt == 2:
                    raise
            await asyncio.sleep(2**attempt)

    async def structured(self, task: str, system: str, payload: dict, schema: type[BaseModel], images=None):
        """Ask Claude for JSON matching `schema` and return it validated.

        Uses the store's "llm" cache for repeated requests and always writes an audit artifact.
        HTTP failures are re-raised as ProviderError with the status code only.
        """
        self.sequence += 1
        sequence = self.sequence
        request = {
            "provider": "anthropic",
            "model": self.settings.anthropic_model,
            "prompt_version": PROMPT_VERSION,
            "task": task,
            "system": EVIDENCE_RULES + "\n" + system,
            "payload": payload,
            "schema": schema.model_json_schema(),
            "images": [img.metadata() for img in images or []],
        }
        # The request dict is both the cache identity and the audit record; images enter it only as metadata.
        key = model_cache_key(request)
        saved = self.store.cache_get("llm", key)
        audit = {"request": request, "started_at": utcnow().isoformat(), "cache_hit": bool(saved)}
        try:
            if saved:
                audit.update(saved)
                return schema.model_validate(saved["output"])
            response = await self._post(
                {
                    "model": self.settings.anthropic_model,
                    "max_tokens": 12000,
                    "system": request["system"],
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": json.dumps(payload, ensure_ascii=False)},
                                *[
                                    part
                                    for img in images or []
                                    for part in (
                                        {"type": "text", "text": json.dumps(img.metadata())},
                                        {
                                            "type": "image",
                                            "source": {
                                                "type": "base64",
                                                "media_type": img.mime_type,
                                                "data": img.encoded(),
                                            },
                                        },
                                    )
                                ],
                            ],
                        }
                    ],
                    "output_config": {
                        "format": {"type": "json_schema", "schema": api_schema(request["schema"])}
                    },
                },
            )
            response.raise_for_status()
            raw = response.json()
            output = "".join(block["text"] for block in raw.get("content", []) if block.get("type") == "text")
            audit["raw_output"] = output
            # Any other stop reason (max_tokens, refusal) means the JSON may be cut off or missing.
            if raw.get("stop_reason") != "end_turn":
                raise ProviderError("Anthropic returned an incomplete or refused response.")
            result = schema.model_validate_json(output)
            saved = {
                "output": result.model_dump(mode="json"),
                "usage": raw.get("usage", {}),
                "returned_model": raw.get("model"),
                "generated_at": utcnow().isoformat(),
            }
            self.store.cache_put("llm", key, saved)
            audit.update(saved)
            return result
        except httpx.HTTPError as exc:
            status = (
                exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else "connection error"
            )
            # The API's own message says what was wrong (an unsupported schema keyword, a bad model id...).
            detail = exc.response.text[:300] if isinstance(exc, httpx.HTTPStatusError) else ""
            raise ProviderError(
                f"Anthropic HTTP {status}; check credentials, model access and quota. {detail}".rstrip()
            ) from None
        finally:
            self.store.artifact(self.run_id, f"model_{sequence:04d}_{task}", audit)
