"""Per-run LLM routing for the compiled CORE graph.

The chat window already chooses a provider and model. The cognitive loop used
to ignore that choice and always call the local OpenAI-compatible client.
This module binds the run config for the duration of each graph node so
Comprehension, Orchestration, Reasoning, Evaluation, and Conversation honor
the same selection.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Mapping, Optional

from app.config.models import PRODUCTION_MODELS, get_default_model, get_model_config

_PROVIDER: ContextVar[Optional[str]] = ContextVar("core_graph_provider", default=None)
_MODEL: ContextVar[Optional[str]] = ContextVar("core_graph_model", default=None)

_CLOUD_PROVIDERS = frozenset({"openai"})
_ANTHROPIC_PROVIDERS = frozenset({"anthropic"})
_LOCAL_PROVIDERS = frozenset({"ollama", "local", "lmstudio"})


def bound_provider() -> Optional[str]:
    """Return the provider bound to the current graph node, if any."""
    return _PROVIDER.get()


def bound_model() -> Optional[str]:
    """Return the model bound to the current graph node, if any."""
    return _MODEL.get()


def uses_cloud_openai() -> bool:
    """True when the bound run asked for the OpenAI cloud API."""
    provider = (bound_provider() or "").strip().lower()
    return provider in _CLOUD_PROVIDERS


def uses_cloud_anthropic() -> bool:
    """True when the bound run asked for Anthropic."""
    provider = (bound_provider() or "").strip().lower()
    return provider in _ANTHROPIC_PROVIDERS


def _resolve_model_id(model: str) -> str:
    """Map a registry key to the provider API id when one exists."""
    cfg = get_model_config(model)
    if cfg is not None:
        return cfg.model_name
    return model


def active_graph_model(fallback: str) -> str:
    """Model id for the current graph call.

    A bound run model wins. Otherwise keep the agent's local-first default.
    """
    model = (bound_model() or "").strip()
    if model:
        return _resolve_model_id(model)
    if uses_cloud_openai():
        return PRODUCTION_MODELS.get("conversation", "gpt-4o-mini")
    if uses_cloud_anthropic():
        return _resolve_model_id("claude-haiku-4-5")
    return fallback or get_default_model("conversation")


def _normalize_config(
    config: Optional[Mapping[str, Any]],
) -> tuple[Optional[str], Optional[str]]:
    if not config:
        return None, None
    provider = config.get("provider")
    model = config.get("model")
    provider_text = str(provider).strip().lower() if provider else None
    model_text = str(model).strip() if model else None
    if provider_text in _LOCAL_PROVIDERS:
        provider_text = "ollama"
    return provider_text, model_text or None


@contextmanager
def bind_graph_llm(config: Optional[Mapping[str, Any]]) -> Iterator[None]:
    """Bind provider/model from a run config for the current node."""
    provider, model = _normalize_config(config)
    provider_token = _PROVIDER.set(provider)
    model_token = _MODEL.set(model)
    try:
        yield
    finally:
        _PROVIDER.reset(provider_token)
        _MODEL.reset(model_token)
