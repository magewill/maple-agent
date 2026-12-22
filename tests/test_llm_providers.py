from __future__ import annotations

from typing import Any, cast
import httpx
import openai
import pytest
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from maple.llm.conformance import run_provider_conformance
from maple.llm.config import LLMSettings
from maple.llm.contracts import ProviderCapabilities
from maple.llm.errors import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMConnectionError,
    LLMContentPolicyError,
    LLMError,
    LLMMissingDependencyError,
    LLMProviderError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
    LLMUnsupportedProviderError,
)
from maple.llm.factory import (
    create_builtin_provider_registry,
    create_llm,
    get_provider_capabilities,
)
from maple.llm.provider import ProviderAdapter
from maple.llm.providers.gemini import GeminiProvider
from maple.llm.providers.openai import OpenAIProvider
from maple.llm.registry import ProviderRegistry


def _settings(provider: str = "openai", *, timeout: float = 30.0) -> LLMSettings:
    return LLMSettings(
        provider=provider,
        model="gpt-test",
        base_url="https://example.invalid/v1",
        api_key=SecretStr("sk-provider-secret"),
        timeout_seconds=timeout,
    )


def _request() -> Any:
    return cast(Any, httpx.Request("POST", "https://example.invalid/v1/chat/completions"))


def _response(status: int) -> Any:
    return cast(
        Any,
        httpx.Response(
            status,
            request=_request(),
            json={"error": {"message": "detail"}},
        ),
    )


def test_openai_provider_capabilities_and_offline_model_creation() -> None:
    provider = OpenAIProvider()
    assert isinstance(provider, ProviderAdapter)
    caps = provider.capabilities
    assert caps.provider_id == "openai"
    assert caps.supported is True
    assert caps.supports_tool_calling and caps.supports_structured_output
    assert caps.supports_streaming and caps.supports_timeout
    assert caps.supported_capability_names() == [
        "tool_calling",
        "structured_output",
        "streaming",
        "timeout",
    ]

    model = provider.create_model(_settings(timeout=12.5))
    assert isinstance(model, BaseChatModel)
    assert getattr(model, "model_name") == "gpt-test"
    assert getattr(model, "openai_api_base") == "https://example.invalid/v1"
    assert getattr(model, "max_retries") == 0
    assert getattr(model, "request_timeout") == 12.5
    assert "sk-provider-secret" not in repr(getattr(model, "openai_api_key"))


def test_openai_provider_classifies_sdk_errors_without_leaking_details() -> None:
    provider = OpenAIProvider()
    cases: list[tuple[Exception, type[LLMError], bool]] = [
        (openai.APITimeoutError(request=cast(Any, httpx.Request("POST", "https://x"))), LLMTimeoutError, True),
        (openai.RateLimitError("secret detail", response=_response(429), body=None), LLMRateLimitError, True),
        (
            openai.AuthenticationError("secret detail", response=_response(401), body=None),
            LLMAuthenticationError,
            False,
        ),
        (
            openai.APIConnectionError(request=cast(Any, httpx.Request("POST", "https://x"))),
            LLMConnectionError,
            True,
        ),
        (
            openai.InternalServerError("secret detail", response=_response(500), body=None),
            LLMServerError,
            True,
        ),
        (
            openai.BadRequestError(
                "secret detail",
                response=_response(400),
                body={"error": {"code": "content_policy_violation"}},
            ),
            LLMContentPolicyError,
            False,
        ),
        (
            openai.BadRequestError("secret detail", response=_response(400), body=None),
            LLMError,
            False,
        ),
    ]
    for exc, expected, retryable in cases:
        classified = provider.classify_error(exc)
        assert isinstance(classified, expected)
        assert classified.retryable is retryable
        assert "secret detail" not in str(classified)
    existing = LLMRateLimitError("keep")
    assert provider.classify_error(existing) is existing
    assert isinstance(provider.classify_error(TimeoutError("secret")), LLMTimeoutError)
    assert isinstance(provider.classify_error(ValueError("secret")), LLMProviderError)


def test_gemini_provider_is_explicitly_unsupported() -> None:
    provider = GeminiProvider()
    caps = provider.capabilities
    assert caps.provider_id == "gemini"
    assert caps.supported is False
    assert not caps.supports_tool_calling
    assert not caps.supports_structured_output
    assert not caps.supports_streaming
    assert not caps.supports_timeout
    assert caps.reason is not None and "langchain-gemini" in caps.reason
    assert caps.alternative is not None and "openai" in caps.alternative
    with pytest.raises(LLMUnsupportedProviderError) as excinfo:
        provider.create_model(_settings("gemini"))
    assert "sk-provider-secret" not in str(excinfo.value)


def test_builtin_registry_openai_gemini_and_unknown_provider() -> None:
    registry = create_builtin_provider_registry()
    assert registry.ids() == ["gemini", "openai"]
    assert registry.supported_ids() == ["openai"]
    assert registry.get_capabilities("openai").supported is True
    gemini_caps = registry.get_capabilities("gemini")
    assert gemini_caps.supported is False
    assert gemini_caps.reason is not None

    model = create_llm(_settings())
    assert isinstance(model, BaseChatModel)
    caps = get_provider_capabilities(_settings())
    assert caps.provider_id == "openai"

    with pytest.raises(LLMUnsupportedProviderError) as excinfo:
        create_llm(_settings(" GEMINI "))
    message = str(excinfo.value)
    assert "gemini" in message.lower()
    assert "openai" in message
    assert "langchain-gemini" in message
    assert "sk-provider-secret" not in message

    with pytest.raises(LLMUnsupportedProviderError) as excinfo:
        create_llm(_settings("anthropic"))
    message = str(excinfo.value)
    assert "anthropic" in message
    assert "openai" in message


def test_registry_duplicate_invalid_and_missing_dependency() -> None:
    registry = ProviderRegistry()

    class _Adapter:
        @property
        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(provider_id="fake", supported=True)

        def create_model(self, settings: LLMSettings) -> BaseChatModel:
            _ = settings
            raise RuntimeError

        def classify_error(self, exc: Exception) -> LLMError:
            _ = exc
            return LLMProviderError("fake")

    registry.register("Fake", lambda: _Adapter())
    assert registry.ids() == ["fake"]
    assert registry.supported_ids() == ["fake"]
    with pytest.raises(LLMConfigurationError) as excinfo:
        registry.register("fake", lambda: _Adapter())
    assert "fake" in str(excinfo.value)
    with pytest.raises(LLMConfigurationError):
        registry.register("  ", lambda: _Adapter())

    def _missing_loader() -> ProviderAdapter:
        raise ImportError(
            "No module named 'missing-provider-sdk'", name="missing-provider-sdk"
        )

    registry.register("missing", _missing_loader)
    with pytest.raises(LLMMissingDependencyError) as excinfo:
        registry.get_adapter("missing")
    assert "missing-provider-sdk" in str(excinfo.value)

    class _MismatchAdapter:
        @property
        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(provider_id="other", supported=True)

        def create_model(self, settings: LLMSettings) -> BaseChatModel:
            _ = settings
            raise AssertionError

        def classify_error(self, exc: Exception) -> LLMError:
            _ = exc
            return LLMProviderError("fake")

    registry.register("mismatch", lambda: _MismatchAdapter())
    with pytest.raises(LLMConfigurationError) as excinfo:
        registry.get_adapter("mismatch")
    assert "不一致" in str(excinfo.value)

    with pytest.raises(LLMUnsupportedProviderError) as excinfo:
        registry.get_adapter("unknown")
    assert "fake" in str(excinfo.value)



def test_custom_partial_provider_registration_and_capability_rejection() -> None:
    from langchain_core.tools import tool
    from pydantic import BaseModel

    from maple.llm.agent import AgentService
    from maple.llm.client import chat, chat_structured, stream_chat
    from maple.llm.contracts import ChatRequest
    from maple.llm.errors import LLMUnsupportedCapabilityError
    from maple.llm.tools.registry import declare_tool

    from maple.llm.testing import ScriptedChatModel, make_ai_message

    class _StructuredResult(BaseModel):
        value: str

    @tool
    def lookup(key: str) -> str:
        """Look up."""
        return f"value:{key}"

    lookup = declare_tool(lookup, side_effect=False)
    model = ScriptedChatModel(
        responses=[
            make_ai_message("partial answer"),
            make_ai_message("agent answer"),
        ]
    )

    class _PartialAdapter:
        @property
        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                provider_id="partial",
                supported=True,
                supports_tool_calling=True,
                supports_structured_output=False,
                supports_streaming=False,
                supports_timeout=True,
            )

        def create_model(self, settings: LLMSettings) -> ScriptedChatModel:
            _ = settings
            return model

        def classify_error(self, exc: Exception) -> LLMError:
            _ = exc
            return LLMProviderError("partial failed")

    registry = ProviderRegistry()
    registry.register("partial", lambda: _PartialAdapter())
    settings = _settings("partial")
    response = chat(ChatRequest(prompt="hi"), settings=settings, registry=registry)
    assert response.content == "partial answer"
    assert response.provider == "partial"
    assert response.model == "gpt-test"

    with pytest.raises(LLMUnsupportedCapabilityError):
        chat_structured(
            ChatRequest(prompt="x"), _StructuredResult, settings=settings, registry=registry
        )
    with pytest.raises(LLMUnsupportedCapabilityError):
        list(stream_chat(ChatRequest(prompt="x"), settings=settings, registry=registry))

    service = AgentService(
        system_prompt="sys", tools=[lookup], settings=settings, registry=registry
    )
    assert service.run(ChatRequest(prompt="agent")).content == "agent answer"


def test_unselected_adapter_missing_dependency_does_not_affect_active() -> None:
    registry = create_builtin_provider_registry()

    def _missing_loader() -> ProviderAdapter:
        raise ImportError("No module named 'missing-provider-sdk'", name="missing-provider-sdk")

    registry.register("broken", _missing_loader)
    assert registry.supported_ids() == ["openai"]
    assert isinstance(create_llm(_settings(), registry=registry), BaseChatModel)
    with pytest.raises(LLMMissingDependencyError) as excinfo:
        registry.get_adapter("broken")
    assert "missing-provider-sdk" in str(excinfo.value)
    report = run_provider_conformance("broken", registry=registry)
    assert report.passed is False
    assert report.failed_names == ["provider_registration"]


def test_provider_conformance_reports_and_failure_isolation() -> None:
    from pydantic import SecretStr

    from maple.llm.conformance import run_provider_conformance

    registry = create_builtin_provider_registry()
    openai_report = run_provider_conformance("openai", registry=registry)
    assert openai_report.passed is True
    assert openai_report.provider_id == "openai"
    assert [result.name for result in openai_report.results] == [
        "provider_registration",
        "capabilities_declaration",
        "model_creation",
        "error_classification",
    ]
    assert openai_report.failed_names == []

    gemini_report = run_provider_conformance("gemini", registry=registry)
    assert gemini_report.passed is True
    model_check = next(
        result for result in gemini_report.results if result.name == "model_creation"
    )
    assert "跳过" in model_check.message

    unknown_report = run_provider_conformance("missing-provider", registry=registry)
    assert unknown_report.passed is False
    assert unknown_report.failed_names == ["provider_registration"]
    assert "openai" in unknown_report.results[0].message

    class _BadCreateAdapter:
        @property
        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                provider_id="bad-create", supported=True, supports_tool_calling=True
            )

        def create_model(self, settings: LLMSettings) -> BaseChatModel:
            _ = settings
            raise RuntimeError("secret sk-bad-create")

        def classify_error(self, exc: Exception) -> LLMError:
            _ = exc
            return LLMTimeoutError("超时")

    registry.register("bad-create", lambda: _BadCreateAdapter())
    bad_report = run_provider_conformance("bad-create", registry=registry)
    assert bad_report.passed is False
    assert "model_creation" in bad_report.failed_names
    assert "secret" not in str(bad_report)

    class _MismatchAdapter:
        @property
        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(provider_id="other", supported=True)

        def create_model(self, settings: LLMSettings) -> BaseChatModel:
            _ = settings
            raise AssertionError

        def classify_error(self, exc: Exception) -> LLMError:
            _ = exc
            return LLMProviderError("x")

    registry.register("mismatch", lambda: _MismatchAdapter())
    mismatch_report = run_provider_conformance("mismatch", registry=registry)
    assert mismatch_report.passed is False
    assert "provider_registration" in mismatch_report.failed_names
    _ = SecretStr


def test_openai_provider_requests_stream_usage() -> None:
    model = OpenAIProvider().create_model(_settings())
    assert getattr(model, "stream_usage") is True


def test_timeout_capability_is_enforced_for_capabilities_and_registry() -> None:
    from maple.llm.agent import AgentService
    from maple.llm.client import chat
    from maple.llm.contracts import ChatRequest
    from maple.llm.errors import LLMUnsupportedCapabilityError

    from maple.llm.testing import ScriptedChatModel, make_ai_message

    caps = ProviderCapabilities(
        provider_id="notimeout",
        supported=True,
        supports_tool_calling=True,
        supports_structured_output=True,
        supports_streaming=True,
        supports_timeout=False,
    )
    model = ScriptedChatModel(responses=[make_ai_message("never")])
    with pytest.raises(LLMUnsupportedCapabilityError) as excinfo:
        chat(ChatRequest(prompt="hi"), llm=model, capabilities=caps)
    assert "timeout" in str(excinfo.value)
    with pytest.raises(LLMUnsupportedCapabilityError):
        AgentService(system_prompt="sys", llm=model, capabilities=caps)
    assert model.recorded_inputs == []

    class _NoTimeoutAdapter:
        @property
        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                provider_id="notimeout-provider",
                supported=True,
                supports_timeout=False,
            )

        def create_model(self, settings: LLMSettings) -> BaseChatModel:
            _ = settings
            return ScriptedChatModel(responses=[make_ai_message("never")])

        def classify_error(self, exc: Exception) -> LLMError:
            _ = exc
            return LLMProviderError("x")

    registry = ProviderRegistry()
    registry.register("notimeout-provider", lambda: _NoTimeoutAdapter())
    with pytest.raises(LLMUnsupportedCapabilityError):
        create_llm(_settings("notimeout-provider"), registry=registry)


def test_adapter_capabilities_and_classifier_failures_are_isolated() -> None:
    from maple.llm.errors import LLMConfigurationError

    registry = ProviderRegistry()

    class _BadCapabilitiesAdapter:
        @property
        def capabilities(self) -> ProviderCapabilities:
            raise RuntimeError("secret capability failure")

        def create_model(self, settings: LLMSettings) -> BaseChatModel:
            _ = settings
            raise AssertionError

        def classify_error(self, exc: Exception) -> LLMError:
            _ = exc
            return LLMProviderError("x")

    registry.register("bad-caps", lambda: _BadCapabilitiesAdapter())
    with pytest.raises(LLMConfigurationError) as excinfo:
        registry.get_adapter("bad-caps")
    assert "secret" not in str(excinfo.value)
    report = run_provider_conformance("bad-caps", registry=registry)
    assert report.passed is False
    assert report.failed_names == ["provider_registration"]
    assert "secret" not in str(report)

    class _BadClassifierAdapter:
        @property
        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                provider_id="bad-classifier",
                supported=True,
                supports_timeout=True,
            )

        def create_model(self, settings: LLMSettings) -> BaseChatModel:
            _ = settings
            raise AssertionError

        def classify_error(self, exc: Exception) -> LLMError:
            _ = exc
            raise RuntimeError("secret classifier failure")

    registry.register("bad-classifier", lambda: _BadClassifierAdapter())
    classified = registry.classify_error("bad-classifier", TimeoutError("secret"))
    assert isinstance(classified, LLMError)
    assert "secret" not in str(classified)
