from __future__ import annotations

import pytest
from pydantic import SecretStr

from maple.llm.config import LLMConfig, LLMSettings
from maple.llm.conformance import ProviderConformanceRunner
from maple.llm.factory import ProviderFactory
from maple.llm.tracing import TracingService
from maple.rag.backends.memory import MemoryRagBackend
from maple.rag.conformance import RagConformanceRunner
from maple.rag.config import RagConfig, RagSettings
from maple.rag.factory import RagFactory
from maple.rag.fusion import ReciprocalRankFusion
from maple.rag.negotiation import CapabilityNegotiator
from maple.rag.contracts import RetrievalMode, RetrievalRequest


def _llm_settings() -> LLMSettings:
    return LLMSettings(
        provider="openai",
        model="gpt-test",
        base_url="https://example.invalid/v1",
        api_key=SecretStr("sk-oop-test"),
    )


def test_config_services_load_settings_and_expose_getters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_MODEL", "model-oop")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-oop-test")
    llm_config = LLMConfig(env_loader=lambda: None)
    settings = llm_config.load_settings()
    assert settings.model == "model-oop"
    assert llm_config.get_model() == "model-oop"
    assert llm_config.get_base_url() == "https://example.invalid/v1"
    assert llm_config.get_api_key() == "sk-oop-test"

    monkeypatch.setenv("RAG_BACKEND", " Memory ")
    assert RagConfig(env_loader=lambda: None).load_settings().backend_id == "memory"


def test_provider_factory_builds_registry_model_and_capabilities() -> None:
    factory = ProviderFactory()
    registry = factory.create_builtin_provider_registry()
    assert registry.ids() == ["gemini", "openai"]
    settings = _llm_settings()
    model = factory.create_llm(settings=settings)
    assert model is not None
    capabilities = factory.get_provider_capabilities(settings=settings)
    assert capabilities.provider_id == "openai"
    assert capabilities.supported is True


def test_tracing_service_handles_callbacks_and_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = TracingService()
    monkeypatch.setattr(
        TracingService, "get_langfuse_handler", lambda self: "handler"
    )
    assert service.build_callbacks(["custom"]) == ["custom", "handler"]

    monkeypatch.setenv("LLM_TRACE_CONTENT", "true")
    assert "content" in service.trace_content_output("visible")
    monkeypatch.setenv("LLM_TRACE_CONTENT", "false")
    assert "content_length" in service.trace_content_output("visible")


def test_rag_factory_negotiator_and_fusion_classes() -> None:
    factory = RagFactory()
    registry = factory.create_builtin_registry()
    assert registry.ids() == ["memory"]
    backend = factory.create_backend(RagSettings(backend_id="memory"))
    assert backend.capabilities.backend_id == "memory"

    negotiator = CapabilityNegotiator()
    request = RetrievalRequest(
        collection="c", mode=RetrievalMode.KEYWORD, query="query", top_k=2
    )
    plan = negotiator.resolve_retrieval_plan(backend.capabilities, request)
    assert plan.execution == "native"

    fusion = ReciprocalRankFusion(k=60)
    assert fusion.fuse([], [], top_k=2) == []
    with pytest.raises(ValueError):
        ReciprocalRankFusion(k=0)


def test_conformance_runners_are_reusable_service_objects() -> None:
    provider_report = ProviderConformanceRunner().run("gemini")
    assert provider_report.provider_id == "gemini"
    assert provider_report.passed is True

    rag_report = RagConformanceRunner().run(lambda: MemoryRagBackend())
    assert rag_report.passed is True

def test_legacy_module_monkeypatch_hooks_still_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any, cast

    import maple.llm.config as llm_config
    import maple.llm.factory as llm_factory
    import maple.llm.tracing as tracing
    import maple.rag.config as rag_config

    env_values = {
        "LLM_MODEL": "patched-model",
        "LLM_BASE_URL": "https://patched.invalid/v1",
        "LLM_API_KEY": "sk-patched",
    }
    monkeypatch.setattr(llm_config, "load_env", lambda: None)
    monkeypatch.setattr(
        llm_config, "require_env", lambda name: env_values[name]
    )
    assert llm_config.load_settings().model == "patched-model"
    assert llm_config.get_model() == "patched-model"

    monkeypatch.setattr(rag_config, "load_env", lambda: None)
    monkeypatch.setattr(
        rag_config,
        "require_env",
        lambda name: "memory" if name == "RAG_BACKEND" else "ignored",
    )
    assert rag_config.load_rag_settings().backend_id == "memory"

    sentinel: Any = object()
    monkeypatch.setattr(
        tracing, "get_langfuse_handler", lambda: sentinel
    )
    assert tracing.build_callbacks(["custom"]) == ["custom", sentinel]

    class _StubRegistry:
        def create_model(self, settings: Any) -> Any:
            _ = settings
            return sentinel

    monkeypatch.setattr(
        llm_factory,
        "create_builtin_provider_registry",
        lambda: cast(Any, _StubRegistry()),
    )
    assert llm_factory.create_llm(_llm_settings()) is sentinel
