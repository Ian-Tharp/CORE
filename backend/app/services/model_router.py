"""
CORE Model Router - Dynamic model selection and routing.

Provides:
- Route requests to different LLM providers (Ollama, OpenAI, Anthropic)
- Task-based model selection (simple → fast local, complex → powerful cloud)
- Fallback chains when primary model fails
- Cost tracking and optimization

"""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Optional, Dict, Any, List, Literal
from enum import Enum
from dataclasses import dataclass

from openai import AsyncOpenAI, OpenAI
import logging

logger = logging.getLogger(__name__)


class ModelProvider(str, Enum):
    """Supported model providers."""

    OLLAMA = "ollama"
    LMSTUDIO = "lmstudio"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class ModelTier(str, Enum):
    """Model capability tiers."""

    FAST = "fast"  # Quick, cheap, good for simple tasks
    BALANCED = "balanced"  # Good balance of speed and quality
    POWERFUL = "powerful"  # Best quality, slower/expensive


@dataclass
class ModelConfig:
    """Configuration for a specific model."""

    id: str
    provider: ModelProvider
    tier: ModelTier
    display_name: str
    context_window: int
    cost_per_1k_input: float  # USD
    cost_per_1k_output: float  # USD
    supports_tools: bool = True
    supports_vision: bool = False
    supports_streaming: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "provider": self.provider.value,
            "tier": self.tier.value,
            "display_name": self.display_name,
            "context_window": self.context_window,
            "supports_tools": self.supports_tools,
            "supports_vision": self.supports_vision,
        }


# Available models registry
MODELS: Dict[str, ModelConfig] = {
    # Ollama (local, free)
    "gpt-oss:20b": ModelConfig(
        id="gpt-oss:20b",
        provider=ModelProvider.OLLAMA,
        tier=ModelTier.BALANCED,
        display_name="GPT-OSS 20B (Local)",
        context_window=8192,
        cost_per_1k_input=0.0,
        cost_per_1k_output=0.0,
    ),
    "llama3.2:latest": ModelConfig(
        id="llama3.2:latest",
        provider=ModelProvider.OLLAMA,
        tier=ModelTier.FAST,
        display_name="Llama 3.2 (Local)",
        context_window=8192,
        cost_per_1k_input=0.0,
        cost_per_1k_output=0.0,
    ),
    "deepseek-r1:32b": ModelConfig(
        id="deepseek-r1:32b",
        provider=ModelProvider.OLLAMA,
        tier=ModelTier.POWERFUL,
        display_name="DeepSeek R1 32B (Local)",
        context_window=32768,
        cost_per_1k_input=0.0,
        cost_per_1k_output=0.0,
    ),
    # OpenAI
    "gpt-4o-mini": ModelConfig(
        id="gpt-4o-mini",
        provider=ModelProvider.OPENAI,
        tier=ModelTier.FAST,
        display_name="GPT-4o Mini",
        context_window=128000,
        cost_per_1k_input=0.00015,
        cost_per_1k_output=0.0006,
        supports_vision=True,
    ),
    "gpt-4o": ModelConfig(
        id="gpt-4o",
        provider=ModelProvider.OPENAI,
        tier=ModelTier.BALANCED,
        display_name="GPT-4o",
        context_window=128000,
        cost_per_1k_input=0.0025,
        cost_per_1k_output=0.01,
        supports_vision=True,
    ),
    "o1-preview": ModelConfig(
        id="o1-preview",
        provider=ModelProvider.OPENAI,
        tier=ModelTier.POWERFUL,
        display_name="o1 Preview",
        context_window=128000,
        cost_per_1k_input=0.015,
        cost_per_1k_output=0.06,
        supports_tools=False,
    ),
    # Anthropic
    "claude-3-5-haiku-latest": ModelConfig(
        id="claude-3-5-haiku-latest",
        provider=ModelProvider.ANTHROPIC,
        tier=ModelTier.FAST,
        display_name="Claude 3.5 Haiku",
        context_window=200000,
        cost_per_1k_input=0.0008,
        cost_per_1k_output=0.004,
        supports_vision=True,
    ),
    "claude-sonnet-4-20250514": ModelConfig(
        id="claude-sonnet-4-20250514",
        provider=ModelProvider.ANTHROPIC,
        tier=ModelTier.BALANCED,
        display_name="Claude Sonnet 4",
        context_window=200000,
        cost_per_1k_input=0.003,
        cost_per_1k_output=0.015,
        supports_vision=True,
    ),
    "claude-opus-4-20250514": ModelConfig(
        id="claude-opus-4-20250514",
        provider=ModelProvider.ANTHROPIC,
        tier=ModelTier.POWERFUL,
        display_name="Claude Opus 4",
        context_window=200000,
        cost_per_1k_input=0.015,
        cost_per_1k_output=0.075,
        supports_vision=True,
    ),
}


# Providers that run locally (free, no network egress / no API key required).
LOCAL_PROVIDERS = {ModelProvider.OLLAMA, ModelProvider.LMSTUDIO}


def _register_env_lmstudio_models() -> None:
    """Register LM Studio models named in the ``LMSTUDIO_MODELS`` env var.

    LM Studio serves whatever model the user has loaded over an OpenAI-compatible
    API, so the exact model ids are user-specific and supplied via local config
    rather than hard-coded. Comma-separated, e.g.::

        LMSTUDIO_MODELS=qwen2.5-7b-instruct,llama-3.2-3b-instruct
    """
    raw = os.getenv("LMSTUDIO_MODELS", "")
    context_window = int(os.getenv("LMSTUDIO_CONTEXT_WINDOW", "8192"))
    for model_id in (m.strip() for m in raw.split(",")):
        if model_id:
            MODELS.setdefault(
                model_id,
                ModelConfig(
                    id=model_id,
                    provider=ModelProvider.LMSTUDIO,
                    tier=ModelTier.BALANCED,
                    display_name=f"{model_id} (LM Studio)",
                    context_window=context_window,
                    cost_per_1k_input=0.0,
                    cost_per_1k_output=0.0,
                ),
            )


_register_env_lmstudio_models()


class ModelRouter:
    """
    Routes requests to appropriate models based on task requirements.
    """

    def __init__(self):
        self._clients: Dict[ModelProvider, Any] = {}
        self._usage_stats: Dict[str, Dict[str, Any]] = {}
        self._total_cost = 0.0

        # Default model preferences
        self.default_model = os.getenv("CORE_DEFAULT_MODEL", "gpt-oss:20b")
        self.fallback_chain = ["gpt-oss:20b", "gpt-4o-mini", "claude-3-5-haiku-latest"]

    def get_client(self, provider: ModelProvider):
        """Get or create client for a provider."""
        if provider in self._clients:
            return self._clients[provider]

        if provider == ModelProvider.OLLAMA:
            base_url = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
            client = AsyncOpenAI(base_url=f"{base_url}/v1", api_key="ollama")

        elif provider == ModelProvider.LMSTUDIO:
            # LM Studio exposes an OpenAI-compatible server (default :1234/v1).
            # It ignores the API key on localhost — any non-empty string works.
            # When the backend runs in Docker, point LMSTUDIO_BASE_URL at the host,
            # e.g. http://host.docker.internal:1234/v1
            base_url = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
            api_key = os.getenv("LMSTUDIO_API_KEY", "lm-studio")
            client = AsyncOpenAI(base_url=base_url, api_key=api_key)

        elif provider == ModelProvider.OPENAI:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set")
            client = AsyncOpenAI(api_key=api_key)

        elif provider == ModelProvider.ANTHROPIC:
            # Anthropic uses its own SDK, but we can use OpenAI-compatible endpoint
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY not set")
            # Using anthropic's OpenAI-compatible API
            client = AsyncOpenAI(
                base_url="https://api.anthropic.com/v1", api_key=api_key
            )

        else:
            raise ValueError(f"Unknown provider: {provider}")

        self._clients[provider] = client
        return client

    def get_model_config(self, model_id: str) -> Optional[ModelConfig]:
        """Get configuration for a model."""
        return MODELS.get(model_id)

    def list_models(
        self, provider: Optional[ModelProvider] = None, tier: Optional[ModelTier] = None
    ) -> List[ModelConfig]:
        """List available models with optional filtering."""
        models = list(MODELS.values())

        if provider:
            models = [m for m in models if m.provider == provider]

        if tier:
            models = [m for m in models if m.tier == tier]

        return models

    def select_model(
        self,
        task_type: Literal["simple", "complex", "creative", "reasoning"],
        require_tools: bool = False,
        require_vision: bool = False,
        prefer_local: bool = True,
        max_cost_per_1k: Optional[float] = None,
    ) -> str:
        """
        Automatically select the best model for a task.

        Args:
            task_type: Type of task
            require_tools: Whether tool/function calling is needed
            require_vision: Whether vision capability is needed
            prefer_local: Prefer local models when suitable
            max_cost_per_1k: Maximum cost per 1k tokens

        Returns:
            Model ID
        """
        # Map task types to tiers
        tier_mapping = {
            "simple": ModelTier.FAST,
            "complex": ModelTier.POWERFUL,
            "creative": ModelTier.BALANCED,
            "reasoning": ModelTier.POWERFUL,
        }

        target_tier = tier_mapping.get(task_type, ModelTier.BALANCED)

        # The configured local provider. The *other* local provider's models are
        # excluded from auto-selection — it may not be running on this machine
        # (e.g. an LM Studio box shouldn't auto-pick an Ollama model).
        preferred_local = os.getenv("CORE_LOCAL_PROVIDER", "ollama").strip().lower()
        _other_local = {
            "ollama": ModelProvider.LMSTUDIO,
            "lmstudio": ModelProvider.OLLAMA,
        }.get(preferred_local)

        # Filter candidates
        candidates = []
        for model in MODELS.values():
            # Check requirements
            if require_tools and not model.supports_tools:
                continue
            if require_vision and not model.supports_vision:
                continue
            if max_cost_per_1k and model.cost_per_1k_output > max_cost_per_1k:
                continue
            if _other_local is not None and model.provider == _other_local:
                continue

            candidates.append(model)

        if not candidates:
            return self.default_model

        # Sort by preference
        def score_model(m: ModelConfig) -> tuple:
            tier_match = 0 if m.tier == target_tier else 1
            is_local = 0 if (prefer_local and m.provider in LOCAL_PROVIDERS) else 1
            local_pref = 0 if m.provider.value == preferred_local else 1
            cost = m.cost_per_1k_output
            return (tier_match, is_local, local_pref, cost)

        candidates.sort(key=score_model)
        return candidates[0].id

    # Maps UserIntent.type and UserIntent.task_category values to the
    # task_type dimension understood by select_model().
    # Higher-cost/slower task types get more powerful models.
    _INTENT_TASK_TYPE_MAP: Dict[str, str] = {
        # Fine-grained task categories (task_category)
        "code": "complex",
        "data_analysis": "reasoning",
        "research": "complex",
        "file_management": "simple",
        "communication": "simple",
        # Broad intent types (UserIntent.type)
        "task": "complex",
        "question": "simple",
        "conversation": "simple",
        "clarification": "simple",
    }

    def select_model_for_intent(
        self,
        intent_type: Optional[str],
        task_category: Optional[str] = None,
        require_tools: bool = False,
        require_vision: bool = False,
        prefer_local: bool = True,
    ) -> str:
        """
        Automatically select the best model for a UserIntent.

        Uses ``task_category`` (fine-grained) when present, falling back to
        ``intent_type`` (routing-level).  Both are normalised before lookup so
        hyphenated and upper-case variants resolve correctly.

        Args:
            intent_type: UserIntent.type (e.g. "task", "conversation")
            task_category: UserIntent.task_category (e.g. "code", "research")
            require_tools: Forward to select_model()
            require_vision: Forward to select_model()
            prefer_local: Forward to select_model()

        Returns:
            Model ID string.
        """

        def _normalise(s: Optional[str]) -> Optional[str]:
            if not s:
                return None
            return s.lower().strip().replace("-", "_").replace(" ", "_")

        category_norm = _normalise(task_category)
        type_norm = _normalise(intent_type)

        # Prefer fine-grained category; fall back to broad intent type
        lookup = category_norm if category_norm else type_norm
        task_type = self._INTENT_TASK_TYPE_MAP.get(lookup or "", "complex")

        return self.select_model(
            task_type=task_type,
            require_tools=require_tools,
            require_vision=require_vision,
            prefer_local=prefer_local,
        )

    async def complete(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict]] = None,
        _visited: Optional[set[str]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Send a completion request to the appropriate provider.

        Args:
            model_id: Model identifier
            messages: Chat messages
            temperature: Sampling temperature
            max_tokens: Maximum response tokens
            tools: Optional tool definitions
            **kwargs: Additional provider-specific options

        Returns:
            Completion response
        """
        config = self.get_model_config(model_id)
        if not config:
            raise ValueError(f"Unknown model: {model_id}")

        visited = _visited if _visited is not None else set()
        visited.add(model_id)
        start_time = time.time()

        try:
            client = self.get_client(config.provider)

            # Build request
            request_params = {
                "model": model_id,
                "messages": messages,
                "temperature": temperature,
            }

            if max_tokens:
                request_params["max_tokens"] = max_tokens

            if tools and config.supports_tools:
                request_params["tools"] = tools

            # Make request
            response = await client.chat.completions.create(**request_params)

            # Track usage
            duration = time.time() - start_time
            usage = response.usage

            if usage:
                cost = (usage.prompt_tokens / 1000) * config.cost_per_1k_input + (
                    usage.completion_tokens / 1000
                ) * config.cost_per_1k_output
                self._track_usage(
                    model_id,
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    cost,
                    duration,
                )

            total_tokens = usage.total_tokens if usage else None
            duration_ms = duration * 1000

            # Persist per-request metrics (non-blocking, best-effort)
            try:
                import asyncio
                from app.repository.model_metrics_repository import record_metric

                loop = asyncio.get_running_loop()
                loop.create_task(
                    record_metric(
                        model_id=model_id,
                        latency_ms=duration_ms,
                        success=True,
                        token_count=total_tokens,
                    )
                )
            except Exception:
                pass

            return {
                "content": response.choices[0].message.content,
                "tool_calls": (
                    response.choices[0].message.tool_calls
                    if hasattr(response.choices[0].message, "tool_calls")
                    else None
                ),
                "model": model_id,
                "usage": {
                    "prompt_tokens": usage.prompt_tokens if usage else 0,
                    "completion_tokens": usage.completion_tokens if usage else 0,
                    "total_tokens": usage.total_tokens if usage else 0,
                },
                "duration_ms": duration_ms,
            }

        except Exception as e:
            logger.error(f"Model {model_id} failed: {e}")

            # Persist failure metric (best-effort)
            try:
                import asyncio
                from app.repository.model_metrics_repository import record_metric

                duration_ms = (time.time() - start_time) * 1000
                loop = asyncio.get_running_loop()
                loop.create_task(
                    record_metric(
                        model_id=model_id,
                        latency_ms=duration_ms,
                        success=False,
                    )
                )
            except Exception:
                pass

            # Try each fallback once. Recursive complete() without a visited
            # set ping-pongs between the first two failing models forever.
            for fallback_id in self.fallback_chain:
                if fallback_id in visited:
                    continue
                logger.info(f"Trying fallback model: {fallback_id}")
                try:
                    return await self.complete(
                        fallback_id,
                        messages,
                        temperature,
                        max_tokens,
                        tools,
                        _visited=visited,
                        **kwargs,
                    )
                except Exception:
                    continue

            raise

    def _track_usage(
        self,
        model_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost: float,
        duration: float,
    ):
        """Track usage statistics for a model."""
        if model_id not in self._usage_stats:
            self._usage_stats[model_id] = {
                "requests": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_cost": 0.0,
                "total_duration": 0.0,
            }

        stats = self._usage_stats[model_id]
        stats["requests"] += 1
        stats["prompt_tokens"] += prompt_tokens
        stats["completion_tokens"] += completion_tokens
        stats["total_cost"] += cost
        stats["total_duration"] += duration

        self._total_cost += cost

    def get_usage_stats(self) -> Dict[str, Any]:
        """Get usage statistics for all models."""
        return {
            "by_model": self._usage_stats,
            "total_cost": self._total_cost,
            "total_requests": sum(s["requests"] for s in self._usage_stats.values()),
        }

    def reset_stats(self):
        """Reset usage statistics."""
        self._usage_stats = {}
        self._total_cost = 0.0


# Global router instance
_model_router: Optional[ModelRouter] = None


def get_model_router() -> ModelRouter:
    """Get the global model router instance."""
    global _model_router
    if _model_router is None:
        _model_router = ModelRouter()
    return _model_router
