"""Wrapper around a model provider that limits concurrent calls and pauses it after fatal errors.

Created by factory.create_model; the pipeline and services call it like a provider. Once a quota,
authentication or connection error occurs, further calls of that kind fail at once for the rest of the run.
"""

import asyncio
import re
import time

from .scholarly import ProviderError


class ManagedModel:
    """Delegates to `model`, allowing at most `concurrency` calls at a time and recording call timings.

    `unavailable` maps a call kind ("generation" or "embedding") to the reason it was paused;
    `metrics` collects queue and request durations for each call.
    """

    def __init__(self, model, concurrency=2):
        self.model = model
        self.semaphore = asyncio.Semaphore(concurrency)
        self.unavailable = {}
        self.metrics = []

    async def _call(self, kind, operation, task=None):
        """Run `operation` under the semaphore, unless this kind of call has been paused for the run."""
        waiting = time.monotonic()
        async with self.semaphore:
            started = time.monotonic()
            if kind in self.unavailable:
                raise ProviderError(self.unavailable[kind])
            try:
                result = await operation()
                return result
            except ProviderError as exc:
                # Errors that will not go away by retrying within this run (rate limit or quota exhausted,
                # bad key, unknown model, no embedding support, no connection): stop sending more requests.
                if re.search(
                    r"429|quota|RateLimit|401|403|404|no.*embedding|connection failed", str(exc), re.I
                ):
                    self.unavailable[kind] = f"AI provider paused for this run after: {exc}"
                raise
            finally:
                self.metrics.append(
                    {
                        "kind": kind,
                        "task": task,
                        "queue_seconds": round(started - waiting, 4),
                        "request_seconds": round(time.monotonic() - started, 4),
                    }
                )

    async def structured(self, *args, **kwargs):
        """Forward a structured (schema-validated JSON) generation request to the provider."""
        return await self._call(
            "generation",
            lambda: self.model.structured(*args, **kwargs),
            task=args[0] if args else kwargs.get("task"),
        )

    @property
    def supports_vision(self):
        """Whether the wrapped provider accepts page images."""
        return getattr(self.model, "supports_vision", False)

    @property
    def provider_name(self):
        """Name of the wrapped provider (e.g. "gemini", "mistral"), or None if it does not say."""
        return getattr(self.model, "provider_name", None)

    async def embed(self, texts):
        """Forward an embedding request to the provider."""
        return await self._call("embedding", lambda: self.model.embed(texts))

    async def close(self):
        """Close the provider's HTTP client."""
        await self.model.close()
