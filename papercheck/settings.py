"""Configuration read from PAPERCHECK_* environment variables and .env, plus provider presets.

Settings holds keys, models, budgets and caps; for_run() derives the budgets of one analysis depth.
Used by the API, CLI, launcher and pipeline; saved reports keep their own provider and model.
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent

# OpenAI-compatible providers configured by key and model only: (label, base URL, default model).
PROVIDER_PRESETS = {
    "deepseek": ("DeepSeek", "https://api.deepseek.com", "deepseek-flash"),
    "mistral": ("Mistral", "https://api.mistral.ai/v1", "mistral-small-latest"),
}
PROVIDER_NAMES = {
    "gemini": "Google Gemini",
    "openai": "OpenAI",
    "anthropic": "Anthropic / Claude",
    **{key: value[0] for key, value in PROVIDER_PRESETS.items()},
    "compatible": "Other / local OpenAI-compatible server",
}
# No longer offered (unreliable, too limited or not cheap); saved reports that used them keep their label.
RETIRED_PROVIDERS = {
    "groq": "Groq",
    "xai": "xAI / Grok",
    "openrouter": "OpenRouter",
    "openrouter_free": "OpenRouter (free models)",
}


def provider_label(name):
    """Display name of a provider, including retired ones named in saved reports."""
    return PROVIDER_NAMES.get(name) or RETIRED_PROVIDERS.get(name, name)


# Depths offered before October 2026 that new runs no longer use: they now run as Full papers.
# Saved reports keep their original value.
LEGACY_DEPTHS = {"fast": "full_papers", "balanced": "full_papers"}


def current_depth(depth: str) -> str:
    """The depth a run actually uses: retired values map to their replacement."""
    return LEGACY_DEPTHS.get(depth, depth)


# Settings is a pydantic model too, but its schema is never sent to an LLM, so a docstring is safe.
class Settings(BaseSettings):
    """All configuration of the local server: credentials, model ids, budgets and caps.

    Loaded from the environment and .env at startup; the API can change it at runtime when the user
    configures a provider. Copies (with_model, for_run) are used per run so runs never share changes.
    """

    model_config = SettingsConfigDict(env_prefix="PAPERCHECK_", env_file=ROOT / ".env", extra="ignore")
    data_dir: Path = ROOT / ".papercheck"
    api_url: str = "http://127.0.0.1:8001"
    openai_api_key: str = Field(default="", validation_alias="OPENAI_API_KEY")
    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")
    anthropic_api_key: str = Field(default="", validation_alias="ANTHROPIC_API_KEY")
    anthropic_model: str = "claude-haiku-4-5"
    # Key and model per preset provider (deepseek, mistral), stored as JSON in PAPERCHECK_EXTRA_PROVIDERS.
    extra_providers: dict[str, dict[str, str]] = Field(default_factory=dict)
    # Provider used for "auto"; set when the user configures a provider in the UI.
    preferred_provider: str = "auto"
    openalex_api_key: str = Field(default="", validation_alias="OPENALEX_API_KEY")
    crossref_mailto: str = Field(default="", validation_alias="CROSSREF_MAILTO")
    unpaywall_email: str = Field(default="", validation_alias="UNPAYWALL_EMAIL")
    llm_model: str = "gpt-5.6-luna"
    embedding_model: str = "text-embedding-3-small"
    gemini_model: str = "gemini-3.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    compatible_base_url: str = ""
    compatible_api_key: str = ""
    compatible_model: str = ""
    compatible_embedding_model: str = ""
    # Detailed assessments per report: few enough for a reviewer to double-check each one.
    max_claims: int = Field(default=5, ge=1, le=15)
    # Search candidates kept per claim after merging (results are interleaved across queries first).
    max_candidates: int = Field(default=200, ge=25, le=300)
    # Ranked candidates per claim passed on to comparison and falsification.
    compare_top_k: int = Field(default=25, ge=1, le=30)
    # Successful full-text downloads per run; 0 at abstract-based depths (see for_run).
    max_fulltext_pdfs: int = Field(default=25, ge=0, le=100)
    max_pdf_mb: int = 30
    max_pdf_pages: int = 150
    request_timeout: float = 30
    # Parallel full-text downloads; literature APIs also enforce their own rate limits.
    retrieval_concurrency: int = Field(default=4, ge=1, le=8)
    model_concurrency: int = Field(default=2, ge=1, le=4)
    # Candidates compared with a claim in one model call.
    comparison_batch_size: int = Field(default=12, ge=1, le=12)
    gemini_thinking_level: str = "low"

    def providers(self) -> dict:
        """Status of every offered provider: ready (credentials and model set), model ids, base URL
        and display name. Retired providers are not listed."""
        values = {
            "gemini": {
                "ready": bool(self.gemini_api_key),
                "model": self.gemini_model,
                "embedding_model": self.gemini_embedding_model,
            },
            "openai": {
                "ready": bool(self.openai_api_key),
                "model": self.llm_model,
                "embedding_model": self.embedding_model,
            },
            "anthropic": {
                "ready": bool(self.anthropic_api_key),
                "model": self.anthropic_model,
                "embedding_model": "",
            },
            "compatible": {
                "ready": bool(self.compatible_base_url and self.compatible_model),
                "model": self.compatible_model,
                "embedding_model": self.compatible_embedding_model,
            },
        }
        for name, (_, base_url, model) in PROVIDER_PRESETS.items():
            config = self.provider_config(name)
            values[name] = {
                "ready": bool(config.get("api_key") and config.get("model", model)),
                "model": config.get("model", model),
                "embedding_model": "",
                "base_url": base_url,
            }
        values["compatible"]["base_url"] = self.compatible_base_url
        return {
            name: {**values[name], "name": label, "key_configured": bool(self.api_key_for(name))}
            for name, label in PROVIDER_NAMES.items()
        }

    def provider_config(self, name: str) -> dict:
        """A copy of the stored key/model entry of a preset provider (empty when not configured)."""
        return self.extra_providers.get(name, {}).copy()

    def api_key_for(self, provider: str) -> str:
        """The stored API key of one provider; never included in reports or the public configuration."""
        if provider in PROVIDER_PRESETS:
            return self.provider_config(provider).get("api_key", "")
        field = {
            "gemini": "gemini_api_key",
            "openai": "openai_api_key",
            "anthropic": "anthropic_api_key",
            "compatible": "compatible_api_key",
        }[provider]
        return getattr(self, field)

    def with_model(self, provider: str, model: str | None):
        """A deep copy of these settings with `model` set for `provider` (unchanged when model is empty)."""
        snapshot = self.model_copy(deep=True)
        if model:
            if provider in PROVIDER_PRESETS:
                snapshot.extra_providers.setdefault(provider, {})["model"] = model
            else:
                field = {
                    "gemini": "gemini_model",
                    "openai": "llm_model",
                    "anthropic": "anthropic_model",
                    "compatible": "compatible_model",
                }[provider]
                setattr(snapshot, field, model)
        return snapshot

    def for_run(self, depth: str, sources_per_claim: int | None = None, max_claims: int | None = None):
        """A copy of these settings with the budgets of one analysis depth, source and claim limit."""
        depth = current_depth(depth)
        settings = self.model_copy(deep=True)
        if max_claims is not None:
            settings.max_claims = max_claims
        if depth == "debug":
            settings.max_claims = 1
        if depth in {"debug", "ultrafast", "abstract_only", "abstract_first"}:
            # Abstract-based depths: a smaller candidate pool and no up-front full-text downloads.
            settings.max_candidates = min(settings.max_candidates, 50)
            settings.compare_top_k = min(settings.compare_top_k, 6)
            settings.max_fulltext_pdfs = 0
        if sources_per_claim is not None:
            settings.compare_top_k = sources_per_claim
            if depth == "full_papers":
                settings.max_fulltext_pdfs = min(100, sources_per_claim * settings.max_claims)
        return settings

    def resolve_provider(self, requested: str = "auto") -> str:
        """Turn "auto" into a concrete provider: the preferred one, else the first ready, else gemini."""
        if requested != "auto":
            return requested
        if self.preferred_provider in PROVIDER_NAMES:
            return self.preferred_provider
        return next((name for name, info in self.providers().items() if info["ready"]), "gemini")

    def public_config(self) -> dict:
        """Configuration safe to show or save (health endpoint, run manifest): no credentials."""
        return {
            "live_ready": any(p["ready"] for p in self.providers().values()),
            "providers": self.providers(),
            "default_provider": self.resolve_provider(),
            "openalex_key_configured": bool(self.openalex_api_key),
            "crossref_email_configured": bool(self.crossref_mailto),
            "unpaywall_configured": bool(self.unpaywall_email),
            "llm_model": self.llm_model,
            "embedding_model": self.embedding_model,
            "max_claims": self.max_claims,
            "max_candidates": self.max_candidates,
            "compare_top_k": self.compare_top_k,
            "max_fulltext_pdfs": self.max_fulltext_pdfs,
        }
