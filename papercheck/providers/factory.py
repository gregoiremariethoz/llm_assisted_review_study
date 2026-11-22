"""Builds the AI model object for a run; called by the pipeline when a run starts."""

from ..settings import PROVIDER_PRESETS
from .anthropic_provider import AnthropicProvider
from .demo import DemoModel
from .gemini_provider import GeminiProvider
from .managed import ManagedModel
from .openai_provider import OpenAIProvider


def create_model(settings, store, run_id, mode, provider="auto"):
    """Return the model for this run: DemoModel in demo mode, otherwise a provider inside ManagedModel.

    `provider` "auto" is resolved from the saved settings. Presets such as Mistral or DeepSeek run
    through the OpenAI-compatible client with their own base URL, key and default model.
    """
    if mode == "demo":
        return DemoModel()
    provider = settings.resolve_provider(provider)
    if provider == "gemini":
        model = GeminiProvider(settings, store, run_id)
    elif provider == "anthropic":
        model = AnthropicProvider(settings, store, run_id)
    else:
        if provider in PROVIDER_PRESETS:
            # Work on a copy so the preset's endpoint and key do not leak into the shared settings.
            settings = settings.model_copy(deep=True)
            config = settings.provider_config(provider)
            _, settings.compatible_base_url, default_model = PROVIDER_PRESETS[provider]
            settings.compatible_api_key = config.get("api_key", "")
            settings.compatible_model = config.get("model", default_model)
            # Presets are used for generation only; no embedding model is configured for them.
            settings.compatible_embedding_model = ""
        model = OpenAIProvider(settings, store, run_id, compatible=provider != "openai")
        model.provider_name = provider
    return ManagedModel(model, settings.model_concurrency)
