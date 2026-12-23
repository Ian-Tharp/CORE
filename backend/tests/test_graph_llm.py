"""Graph LLM binding: provider/model from run config reach the C-O-R-E calls."""

from unittest.mock import MagicMock, patch

from app.core.agents.graph_llm import (
    active_graph_model,
    bind_graph_llm,
    bound_provider,
    uses_cloud_anthropic,
    uses_cloud_openai,
)
from app.dependencies import get_openai_client_sync


def test_unbound_graph_stays_local_first() -> None:
    assert bound_provider() is None
    assert uses_cloud_openai() is False
    assert active_graph_model("phi3:mini") == "phi3:mini"


def test_openai_provider_binds_cloud_client() -> None:
    cloud = MagicMock(name="cloud-client")
    local = MagicMock(name="local-client")
    with (
        patch("app.dependencies._get_openai_client_sync", return_value=cloud),
        patch("app.dependencies.get_ollama_client_sync", return_value=local),
        bind_graph_llm({"provider": "openai", "model": "gpt-4o-mini"}),
    ):
        assert uses_cloud_openai() is True
        assert active_graph_model("phi3:mini") == "gpt-4o-mini"
        assert get_openai_client_sync() is cloud
    assert bound_provider() is None
    with patch("app.dependencies.get_ollama_client_sync", return_value=local):
        assert get_openai_client_sync() is local


def test_anthropic_provider_binds_compat_client_and_resolves_model() -> None:
    cloud = MagicMock(name="anthropic-compat-client")
    local = MagicMock(name="local-client")
    with (
        patch("app.dependencies._get_anthropic_openai_compat_sync", return_value=cloud),
        patch("app.dependencies.get_ollama_client_sync", return_value=local),
        bind_graph_llm({"provider": "anthropic", "model": "claude-haiku-4-5"}),
    ):
        assert uses_cloud_anthropic() is True
        assert uses_cloud_openai() is False
        assert active_graph_model("phi3:mini") == "claude-haiku-4-5-20251001"
        assert get_openai_client_sync() is cloud


def test_ollama_provider_keeps_local_client() -> None:
    local = MagicMock(name="local-client")
    with (
        patch("app.dependencies.get_ollama_client_sync", return_value=local),
        bind_graph_llm({"provider": "ollama", "model": "phi3:mini"}),
    ):
        assert uses_cloud_openai() is False
        assert get_openai_client_sync() is local
