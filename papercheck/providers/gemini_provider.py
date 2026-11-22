"""Google Gemini provider: structured JSON generation (with page images) and embeddings.

Implements the same contract as OpenAIProvider and shares its prompt rules; created by factory.create_model.
Answers are cached in the store and every call is written to the run's audit artifacts.
"""

import asyncio
import json
import re
import time

import httpx
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from ..models import utcnow
from ..settings import Settings
from ..storage import Store
from .cache_keys import model_cache_key
from .openai_provider import EVIDENCE_RULES, PROMPT_VERSION
from .scholarly import ProviderError


class GeminiProvider:
    """Gemini client for one run; `sequence` numbers the audit artifacts of its model calls."""

    supports_vision = True

    def __init__(self, settings: Settings, store: Store, run_id: str):
        """Create the Gemini client; raises ProviderError if no Gemini API key is configured."""
        if not settings.gemini_api_key:
            raise ProviderError("Set GEMINI_API_KEY in .env to use Gemini.")
        self.settings, self.store, self.run_id = settings, store, run_id
        # The SDK's own retries are switched off (attempts=1) so that _retry below controls all waiting.
        self.client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(timeout=120000, retry_options=types.HttpRetryOptions(attempts=1)),
        )
        self.sequence = 0

    async def close(self):
        """Close the async and sync HTTP clients."""
        await self.client.aio.aclose()
        self.client.close()

    async def _retry(self, operation, audit=None):
        """Run `operation` up to 3 times, waiting between attempts; raise ProviderError when it gives up.

        Each attempt's duration, error and wait are appended to `audit["attempts"]` when `audit` is given.
        """
        for attempt in range(3):
            attempt_metric = {"attempt": attempt + 1}
            if audit is not None:
                audit.setdefault("attempts", []).append(attempt_metric)
            try:
                sent = time.monotonic()
                try:
                    return await operation()
                finally:
                    attempt_metric["request_seconds"] = round(time.monotonic() - sent, 4)
            except httpx.HTTPError as exc:
                attempt_metric["error"] = type(exc).__name__
                # Network error: back off 1 s, then 2 s, before reporting a connection failure.
                if attempt < 2:
                    await asyncio.sleep(2**attempt)
                    continue
                request = getattr(exc, "request", None)
                host = request.url.host if request else "Gemini endpoint"
                raise ProviderError(
                    f"Gemini connection failed to {host} ({type(exc).__name__}); check the network and retry the analysis."
                ) from None
            except errors.APIError as exc:
                attempt_metric["http_status"] = exc.code
                # A 429 for a per-day quota will not clear by waiting, so it is not retried.
                daily_quota = exc.code == 429 and bool(
                    re.search(r"per.?day|daily", json.dumps(getattr(exc, "details", {}) or {}), re.I)
                )
                if exc.code in {429, 500, 502, 503, 504} and attempt < 2 and not daily_quota:
                    # Rate limit or server error: wait 3 s, then 6 s, or longer if Gemini says so, either
                    # in the message ("retry in N s") or in a RetryInfo detail; waits are capped at 60 s.
                    delay = 3 * 2**attempt
                    retry_message = re.search(
                        r"retry in\s+([0-9.]+)s", str(getattr(exc, "message", "")), re.I
                    )
                    if retry_message:
                        delay = max(delay, min(60, float(retry_message[1]) + 1))
                    details = getattr(exc, "details", None) or []
                    if isinstance(details, dict):
                        details = details.get("error", details).get("details", [])
                    for detail in details if isinstance(details, list) else []:
                        retry = (
                            re.fullmatch(r"([0-9.]+)s", str(detail.get("retryDelay", "")))
                            if isinstance(detail, dict)
                            else None
                        )
                        if retry:
                            delay = max(delay, min(60, float(retry[1])))
                    attempt_metric["retry_delay_seconds"] = delay
                    await asyncio.sleep(delay)
                    continue
                # Strip the API key from the error text before it reaches logs or the UI.
                detail = str(getattr(exc, "message", "")).replace(self.settings.gemini_api_key, "[redacted]")[
                    :500
                ]
                raise ProviderError(
                    f"Gemini HTTP {exc.code}: {detail or 'Check model access, service availability and quota.'}"
                ) from None

    async def structured(
        self, task: str, system: str, payload: dict, schema: type[BaseModel], images=None
    ) -> BaseModel:
        """Ask Gemini for JSON matching `schema` and return it validated.

        `task` names the call (used in the audit file name), `payload` is sent as JSON text and `images`
        as inline page images. Uses the store's "llm" cache when the same request was answered before;
        always writes an audit artifact. Raises ProviderError or ValueError (invalid JSON) on failure.
        """
        self.sequence += 1
        sequence = self.sequence
        request = {
            "task": task,
            "prompt_version": PROMPT_VERSION,
            "model": self.settings.gemini_model,
            "provider": "gemini",
            "thinking_level": self.settings.gemini_thinking_level
            if self.settings.gemini_model.startswith("gemini-3")
            else None,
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
            response = await self._retry(
                lambda: self.client.aio.models.generate_content(
                    model=self.settings.gemini_model,
                    contents=[
                        types.Part.from_text(text=json.dumps(payload, ensure_ascii=False)),
                        *[
                            part
                            for img in images or []
                            for part in (
                                types.Part.from_text(text=json.dumps(img.metadata())),
                                types.Part.from_bytes(data=img.content, mime_type=img.mime_type),
                            )
                        ],
                    ],
                    # Gemini enforces the JSON schema itself; thinking_level only applies to gemini-3 models.
                    config=types.GenerateContentConfig(
                        system_instruction=request["system"],
                        response_mime_type="application/json",
                        response_json_schema=schema.model_json_schema(),
                        max_output_tokens=14000,
                        thinking_config=types.ThinkingConfig(
                            thinking_level=self.settings.gemini_thinking_level
                        )
                        if self.settings.gemini_model.startswith("gemini-3")
                        else None,
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                    ),
                ),
                audit=audit,
            )
            if not response.text:
                raise ProviderError("Gemini returned no structured text (possibly a refusal or token limit).")
            audit["raw_output"] = response.text
            result = schema.model_validate_json(response.text)
            saved = {
                "output": result.model_dump(mode="json"),
                "returned_model": response.model_version,
                "usage": response.usage_metadata.model_dump(mode="json") if response.usage_metadata else {},
                "generated_at": utcnow().isoformat(),
            }
            audit.update(saved)
            self.store.cache_put("llm", key, saved)
            return result
        except (ProviderError, ValueError) as exc:
            audit["error"] = type(exc).__name__
            raise
        finally:
            self.store.artifact(self.run_id, f"model_{sequence:04d}_{task}", audit)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return a 768-dimension embedding per text, using the "embeddings" cache and batches of 32."""
        # 001 accepts 2048 input tokens. A character bound is deliberately conservative for scientific prose.
        bounded = [text[:5000] for text in texts]
        keys = [json.dumps(["gemini", self.settings.gemini_embedding_model, 768, text]) for text in bounded]
        output = [self.store.cache_get("embeddings", key) for key in keys]
        missing = [i for i, item in enumerate(output) if item is None]
        for offset in range(0, len(missing), 32):
            indices = missing[offset : offset + 32]
            response = await self._retry(
                lambda indices=indices: self.client.aio.models.embed_content(
                    model=self.settings.gemini_embedding_model,
                    contents=[bounded[i] for i in indices],
                    config=types.EmbedContentConfig(
                        output_dimensionality=768, task_type="SEMANTIC_SIMILARITY"
                    ),
                )
            )
            for i, item in zip(indices, response.embeddings or [], strict=True):
                output[i] = item.values
                self.store.cache_put("embeddings", keys[i], item.values)
        return output
