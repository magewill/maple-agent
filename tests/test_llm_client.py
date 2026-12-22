from __future__ import annotations

import asyncio
from typing import Any
import pytest
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, Field, SecretStr

from maple.llm.client import LLMClient, achat, achat_structured, chat, chat_structured
from maple.llm.config import LLMSettings
from maple.llm.contracts import (
    ChatCompletedEvent,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ChatStreamEvent,
    ProviderCapabilities,
)
from maple.llm.errors import (
    LLMCancelledError,
    LLMConfigurationError,
    LLMConnectionError,
    LLMError,
    LLMProviderError,
    LLMRateLimitError,
    LLMStructuredOutputError,
    LLMValidationError,
    LLMTimeoutError,
    LLMUnsupportedCapabilityError,
    LLMUnsupportedProviderError,
)
from maple.llm.factory import create_builtin_provider_registry
from maple.llm.registry import ProviderRegistry

from maple.llm.testing import ScriptedChatModel, StructuredScriptedModel, make_ai_message


class _Person(BaseModel):
    name: str = Field(description="name")
    age: int = Field(ge=0, description="age")


def _settings(provider: str = "openai", model: str = "gpt-test") -> LLMSettings:
    return LLMSettings(
        provider=provider,
        model=model,
        base_url="https://example.invalid/v1",
        api_key=SecretStr("sk-client-secret"),
    )


def test_chat_system_prompt_history_and_metadata() -> None:
    model = ScriptedChatModel(
        responses=[
            make_ai_message("你好", usage=(3, 4), finish_reason="stop", model_name="resp-model")
        ]
    )
    response = chat(
        ChatRequest(
            prompt="现在呢",
            history=[ChatMessage(role="user", content="之前")],
            system_prompt="你是助手",
        ),
        llm=model,
    )
    assert response.content == "你好"
    assert response.finish_reason == "stop"
    assert response.usage is not None
    assert response.usage.input_tokens == 3
    assert response.usage.output_tokens == 4
    assert response.usage.total_tokens == 7
    assert response.model == "resp-model"
    assert response.provider is None
    assert len(model.recorded_inputs) == 1
    roles = [getattr(message, "type", "") for message in model.recorded_inputs[0]]
    assert roles == ["system", "human", "human"]
    assert model.recorded_inputs[0][0].content == "你是助手"


def test_chat_without_metadata_reports_unavailable_usage() -> None:
    from langchain_core.messages import AIMessage

    model = ScriptedChatModel(responses=[AIMessage(content="ok")])
    response = chat(ChatRequest(prompt="hi"), llm=model)
    assert response.content == "ok"
    assert response.finish_reason is None
    assert response.usage is None
    assert response.model is None


def test_chat_settings_registry_sets_provider_model_and_switches_by_config() -> None:
    registry = ProviderRegistry()
    models: dict[str, ScriptedChatModel] = {}

    def _register(provider: str, reply: str) -> None:
        model = ScriptedChatModel(responses=[make_ai_message(reply)])
        models[provider] = model

        class _Adapter:
            @property
            def capabilities(self) -> ProviderCapabilities:
                return ProviderCapabilities(
                    provider_id=provider,
                    supported=True,
                    supports_tool_calling=True,
                    supports_structured_output=True,
                    supports_streaming=True,
                    supports_timeout=True,
                )

            def create_model(self, settings: LLMSettings) -> ScriptedChatModel:
                _ = settings
                return model

            def classify_error(self, exc: Exception) -> LLMError:
                if isinstance(exc, TimeoutError):
                    return LLMTimeoutError("timeout")
                return LLMProviderError("provider failed")

        registry.register(provider, lambda adapter=_Adapter(): adapter)

    _register("fake-a", "A")
    _register("fake-b", "B")
    request = ChatRequest(prompt="hi")
    response_a = chat(request, settings=_settings("fake-a", "model-a"), registry=registry)
    response_b = chat(request, settings=_settings("fake-b", "model-b"), registry=registry)
    assert response_a.content == "A"
    assert response_a.provider == "fake-a"
    assert response_a.model == "model-a"
    assert response_b.content == "B"
    assert response_b.provider == "fake-b"
    assert response_b.model == "model-b"


def test_chat_maps_errors_type_and_preserves_cause_without_leaking() -> None:
    timeout_model = ScriptedChatModel(errors=[TimeoutError("secret path C:/internal token=abc")])
    with pytest.raises(LLMTimeoutError) as excinfo:
        chat(ChatRequest(prompt="hi"), llm=timeout_model)
    assert "secret" not in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, TimeoutError)

    conn_model = ScriptedChatModel(errors=[ConnectionError("secret host")])
    with pytest.raises(LLMConnectionError) as excinfo:
        chat(ChatRequest(prompt="hi"), llm=conn_model)
    assert "secret" not in str(excinfo.value)

    provider_model = ScriptedChatModel(errors=[RuntimeError("secret detail")])
    with pytest.raises(LLMProviderError) as excinfo:
        chat(ChatRequest(prompt="hi"), llm=provider_model)
    assert "secret" not in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, RuntimeError)

    typed_model = ScriptedChatModel(errors=[LLMRateLimitError("限流")])
    with pytest.raises(LLMRateLimitError) as excinfo:
        chat(ChatRequest(prompt="hi"), llm=typed_model)
    assert str(excinfo.value) == "限流"


def test_chat_missing_env_and_unsupported_provider_fail_before_model() -> None:
    with pytest.raises(LLMConfigurationError) as excinfo:
        chat(ChatRequest(prompt="hi"))
    assert "LLM_MODEL" in str(excinfo.value)

    with pytest.raises(LLMUnsupportedProviderError) as excinfo:
        chat(ChatRequest(prompt="hi"), settings=_settings("gemini"))
    message = str(excinfo.value)
    assert "openai" in message
    assert "langchain-gemini" in message
    assert "sk-client-secret" not in message


def test_chat_structured_success_and_validation() -> None:
    expected = _Person(name="张三", age=30)
    model = StructuredScriptedModel(structured_response=expected)
    result = chat_structured(
        ChatRequest(prompt="给我一个人", system_prompt="总是返回结构化结果"),
        _Person,
        llm=model,
    )
    assert result == expected
    assert model.structured_calls == [_Person]
    assert len(model.structured_calls) == 1

    invalid_model = StructuredScriptedModel(structured_response={"name": "x"})
    with pytest.raises(LLMStructuredOutputError) as excinfo:
        chat_structured(ChatRequest(prompt="x"), _Person, llm=invalid_model)
    assert excinfo.value.retryable is True

    parser_model = StructuredScriptedModel(
        structured_error=OutputParserException("secret raw model output")
    )
    with pytest.raises(LLMStructuredOutputError) as excinfo:
        chat_structured(ChatRequest(prompt="x"), _Person, llm=parser_model)
    assert "secret raw" not in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, OutputParserException)

    unsupported_model = StructuredScriptedModel(
        structured_bind_error=NotImplementedError("not supported")
    )
    with pytest.raises(LLMUnsupportedCapabilityError):
        chat_structured(ChatRequest(prompt="x"), _Person, llm=unsupported_model)


def test_chat_structured_capability_rejected_before_model_invocation() -> None:
    limited = ProviderCapabilities(
        provider_id="limited",
        supported=True,
        supports_tool_calling=True,
        supports_structured_output=False,
        supports_streaming=False,
        supports_timeout=True,
    )
    model = StructuredScriptedModel(structured_response=_Person(name="A", age=1))
    with pytest.raises(LLMUnsupportedCapabilityError) as excinfo:
        chat_structured(
            ChatRequest(prompt="x"),
            _Person,
            llm=model,
            capabilities=limited,
        )
    assert "limited" in str(excinfo.value)
    assert model.structured_calls == []
    assert model.recorded_inputs == []


def test_chat_structured_allows_injected_test_double_without_capabilities() -> None:
    expected = _Person(name="B", age=2)
    model = StructuredScriptedModel(structured_response=expected)
    assert chat_structured(ChatRequest(prompt="x"), _Person, llm=model) == expected


def test_existing_provider_registry_capabilities_smoke() -> None:
    registry = create_builtin_provider_registry()
    assert registry.get_capabilities("openai").supports_structured_output is True
    caps: ProviderCapabilities = registry.get_capabilities("openai")
    assert caps.supported is True


def test_chat_structured_with_settings_provider_metadata() -> None:
    registry = ProviderRegistry()
    expected = _Person(name="C", age=3)
    model = StructuredScriptedModel(structured_response=expected)

    class _Adapter:
        @property
        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                provider_id="fake-structured",
                supported=True,
                supports_structured_output=True,
                supports_timeout=True,
            )

        def create_model(self, settings: LLMSettings) -> ScriptedChatModel:
            _ = settings
            return model

        def classify_error(self, exc: Exception) -> LLMError:
            _ = exc
            return LLMProviderError("provider failed")

    registry.register("fake-structured", lambda: _Adapter())
    result = chat_structured(
        ChatRequest(prompt="x"),
        _Person,
        settings=_settings("fake-structured"),
        registry=registry,
    )
    assert result == expected


def test_chat_structured_error_does_not_swallow_typed_error() -> None:
    model = StructuredScriptedModel(structured_error=LLMRateLimitError("限流"))
    with pytest.raises(LLMRateLimitError):
        chat_structured(ChatRequest(prompt="x"), _Person, llm=model)



def test_achat_and_achat_structured_parity() -> None:
    response = make_ai_message(
        "async hi", usage=(3, 4), finish_reason="stop", model_name="resp-model"
    )
    request = ChatRequest(prompt="hi", system_prompt="sys")

    async def _run_chat() -> Any:
        return await achat(
            request, llm=ScriptedChatModel(responses=[response])
        )

    async_response = asyncio.run(_run_chat())
    sync_response = chat(
        request, llm=ScriptedChatModel(responses=[response])
    )
    assert async_response.content == sync_response.content == "async hi"
    assert async_response.finish_reason == sync_response.finish_reason == "stop"
    assert async_response.usage == sync_response.usage
    assert async_response.model == sync_response.model == "resp-model"

    expected = _Person(name="Async", age=5)

    async def _run_structured() -> _Person:
        model = StructuredScriptedModel(structured_response=expected)
        return await achat_structured(ChatRequest(prompt="x"), _Person, llm=model)

    assert asyncio.run(_run_structured()) == expected


def test_achat_structured_cancel_maps_typed_error() -> None:
    model = StructuredScriptedModel(structured_response=_Person(name="A", age=1))

    async def _slow_ainvoke(input: Any, config: Any = None) -> Any:
        _ = (input, config)
        await asyncio.sleep(0.4)
        return model.structured_response

    class _SlowRunnable:
        async def ainvoke(self, input: Any, config: Any = None) -> Any:
            return await _slow_ainvoke(input, config)

    class _SlowStructuredModel(ScriptedChatModel):
        def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
            _ = (schema, kwargs)
            return _SlowRunnable()

    async def _scenario() -> None:
        task = asyncio.create_task(
            achat_structured(
                ChatRequest(prompt="x"),
                _Person,
                llm=_SlowStructuredModel(responses=[]),
            )
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(LLMCancelledError):
            await task

    asyncio.run(_scenario())


def test_achat_cancel_maps_typed_error() -> None:
    model = ScriptedChatModel(
        responses=[make_ai_message("late")], async_delay_seconds=0.4
    )

    async def _scenario() -> None:
        task = asyncio.create_task(achat(ChatRequest(prompt="hi"), llm=model))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(LLMCancelledError):
            await task

    asyncio.run(_scenario())


def test_chat_structured_rejects_non_pydantic_schema() -> None:
    model = StructuredScriptedModel(structured_response={"x": 1})
    with pytest.raises(LLMValidationError):
        chat_structured(ChatRequest(prompt="x"), dict, llm=model)  # type: ignore[arg-type]
    async def _run() -> None:
        with pytest.raises(LLMValidationError):
            await achat_structured(ChatRequest(prompt="x"), dict, llm=model)  # type: ignore[arg-type]

    asyncio.run(_run())


def test_achat_resolves_model_off_event_loop_thread() -> None:
    import threading

    recorded: list[int] = []

    class _ThreadAdapter:
        @property
        def capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                provider_id="thread-provider",
                supported=True,
                supports_tool_calling=True,
                supports_structured_output=True,
                supports_streaming=True,
                supports_timeout=True,
            )

        def create_model(self, settings: LLMSettings) -> ScriptedChatModel:
            _ = settings
            recorded.append(threading.get_ident())
            return ScriptedChatModel(responses=[make_ai_message("offloop")])

        def classify_error(self, exc: Exception) -> LLMError:
            _ = exc
            return LLMProviderError("x")

    registry = ProviderRegistry()
    registry.register("thread-provider", lambda: _ThreadAdapter())

    async def _scenario() -> tuple[int, ChatResponse]:
        loop_thread = threading.get_ident()
        response = await achat(
            ChatRequest(prompt="hi"),
            settings=_settings("thread-provider"),
            registry=registry,
        )
        return loop_thread, response

    loop_thread, response = asyncio.run(_scenario())
    assert response.content == "offloop"
    assert recorded and recorded[0] != loop_thread


def test_llm_client_binds_constructor_defaults_and_allows_call_override() -> None:
    default_model = ScriptedChatModel(
        responses=[make_ai_message("from-default")]
    )
    override_model = ScriptedChatModel(
        responses=[make_ai_message("from-override")]
    )
    client = LLMClient(llm=default_model)

    first = client.chat(ChatRequest(prompt="hi"))
    second = client.chat(ChatRequest(prompt="hi"), llm=override_model)

    assert first.content == "from-default"
    assert second.content == "from-override"
    assert default_model.recorded_inputs and override_model.recorded_inputs


def test_llm_client_structured_async_and_stream_methods() -> None:
    expected = _Person(name="Client", age=7)
    client = LLMClient(
        llm=StructuredScriptedModel(structured_response=expected)
    )
    assert client.chat_structured(ChatRequest(prompt="person"), _Person) == expected

    async def _run_async() -> tuple[ChatResponse, _Person]:
        async_client = LLMClient(
            llm=ScriptedChatModel(responses=[make_ai_message("async-client")])
        )
        async_structured = LLMClient(
            llm=StructuredScriptedModel(structured_response=expected)
        )
        response = await async_client.achat(ChatRequest(prompt="hi"))
        structured = await async_structured.achat_structured(
            ChatRequest(prompt="person"), _Person
        )
        return response, structured

    async_response, async_structured = asyncio.run(_run_async())
    assert async_response.content == "async-client"
    assert async_structured == expected

    stream_client = LLMClient(
        llm=ScriptedChatModel(
            responses=[make_ai_message("stream-client")], stream_chunk_size=3
        )
    )
    events = list(stream_client.stream_chat(ChatRequest(prompt="hi")))
    assert isinstance(events[-1], ChatCompletedEvent)
    assert events[-1].response.content == "stream-client"

    async def _collect_async_stream() -> list[ChatStreamEvent]:
        async_client = LLMClient(
            llm=ScriptedChatModel(
                responses=[make_ai_message("async-stream-client")],
                stream_chunk_size=3,
            )
        )
        return [
            event async for event in async_client.astream_chat(ChatRequest(prompt="hi"))
        ]

    async_events = asyncio.run(_collect_async_stream())
    assert isinstance(async_events[-1], ChatCompletedEvent)
    assert async_events[-1].response.content == "async-stream-client"


def test_llm_client_constructor_settings_are_used_for_model_resolution() -> None:
    client = LLMClient(settings=_settings("gemini"))
    with pytest.raises(LLMUnsupportedProviderError) as excinfo:
        client.chat(ChatRequest(prompt="hi"))
    assert "langchain-gemini" in str(excinfo.value)

def test_llm_client_call_llm_override_does_not_inherit_instance_capabilities() -> None:
    caps = ProviderCapabilities(
        provider_id="provider-a",
        supported=True,
        supports_tool_calling=True,
        supports_structured_output=True,
        supports_streaming=False,
        supports_timeout=True,
    )
    default_model = ScriptedChatModel(responses=[make_ai_message("default")])
    override_model = ScriptedChatModel(
        responses=[make_ai_message("override")]
    )
    client = LLMClient(llm=default_model, capabilities=caps)

    response = client.chat(ChatRequest(prompt="hi"), llm=override_model)
    assert response.content == "override"
    assert response.provider is None
    assert response.model == "fake-model"

    streaming_model = ScriptedChatModel(
        responses=[make_ai_message("stream override")], stream_chunk_size=3
    )
    events = list(
        client.stream_chat(ChatRequest(prompt="hi"), llm=streaming_model)
    )
    assert isinstance(events[-1], ChatCompletedEvent)
    assert events[-1].response.content == "stream override"

    explicit = client.chat(
        ChatRequest(prompt="hi"),
        llm=ScriptedChatModel(responses=[make_ai_message("with caps")]),
        capabilities=caps,
    )
    assert explicit.provider == "provider-a"
