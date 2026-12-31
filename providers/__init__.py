"""Provider registry.

This module maps the provider identifier used by the frontend/API to the
concrete adapter class implementing the shared ``BaseProvider`` interface.
"""

from .base import BaseProvider
from .llama_cpp import LlamaCppProvider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatProvider

REGISTRY = {
    "llama_cpp": LlamaCppProvider,
    "ollama": OllamaProvider,
    "openai_compat": OpenAICompatProvider,
}


def get_provider(name: str, base_url: str, api_key: str = "") -> BaseProvider:
    """Instantiate the provider adapter matching the requested backend name."""
    cls = REGISTRY.get(name)
    if not cls:
        raise ValueError(f"Unsupported provider: {name}")
    return cls(base_url=base_url, api_key=api_key or None)
