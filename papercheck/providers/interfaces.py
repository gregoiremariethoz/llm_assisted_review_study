"""Structural interfaces (typing Protocols) that the pipeline's pluggable parts are expected to satisfy.

They document the contract only; no module imports them at run time, and the concrete classes
(providers, scholarly clients, the PDF parser) do not inherit from them.
"""

from typing import Protocol

from pydantic import BaseModel

from ..models import Candidate, CheckResult, ParsedPaper, SearchQuery


class PaperChecker(Protocol):
    """Runs a whole check on a parsed paper and returns the CheckResult."""

    async def run(self, paper: ParsedPaper) -> CheckResult: ...


class LanguageModel(Protocol):
    """An AI model that answers a named task with JSON validated against a pydantic schema.

    `images` optionally carries PageImage objects for vision-capable models.
    """

    async def structured(
        self, task: str, system: str, payload: dict, schema: type[BaseModel], images=None
    ) -> BaseModel: ...


class Embeddings(Protocol):
    """Turns texts into embedding vectors (one list of floats per text)."""

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class LiteratureProvider(Protocol):
    """Searches a literature source and returns candidates published before `cutoff`."""

    async def search(self, query: SearchQuery, cutoff) -> list[Candidate]: ...


class PDFParser(Protocol):
    """Parses a PDF file on disk into a ParsedPaper."""

    def parse(self, path: str, filename: str | None = None) -> ParsedPaper: ...
