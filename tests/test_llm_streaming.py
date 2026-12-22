from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from langchain_core.tools import tool

from maple.llm.agent import AgentService
from maple.llm.client import astream_chat, chat, stream_chat
from maple.llm.contracts import (
    AgentCompletedEvent,
    ApprovalDecision,
    ApprovalRequiredEvent,
    ChatCompletedEvent,
    ChatRequest,
    ProviderCapabilities,
    TextDeltaEvent,
    ToolResultEvent,
    ToolStartEvent,
)
from maple.llm.errors import (
    LLMCancelledError,
    LLMErrorCategory,
    LLMTimeoutError,
    LLMUnsupportedCapabilityError,
)
from maple.llm.tools.registry import declare_tool

from maple.llm.testing import ScriptedChatModel, make_ai_message


@tool
def lookup(key: str) -> str:
    """Look up a key."""
    return f"value:{key}"


lookup = declare_tool(lookup, side_effect=False)


@tool
def failing_lookup(key: str) -> str:
    """Fail with secret detail."""
    raise RuntimeError("secret internal path token=abc")


failing_lookup = declare_tool(failing_lookup, side_effect=False)


def test_stream_chat_deltas_and_completed_match_non_stream() -> None:
    response = make_ai_message(
        "hello streaming world", usage=(3, 4), finish_reason="stop", model_name="fake-model"
    )
    model = ScriptedChatModel(responses=[response], stream_chunk_size=4)
    events = list(stream_chat(ChatRequest(prompt="hi"), llm=model))
    deltas = [e.text for e in events if isinstance(e, TextDeltaEvent)]
    assert "".join(deltas) == "hello streaming world"
    assert len(deltas) > 1
    assert isinstance(events[-1], ChatCompletedEvent)
    completed = events[-1].response
    assert completed.content == "hello streaming world"
    assert completed.finish_reason == "stop"
    assert completed.usage is not None and completed.usage.total_tokens == 7
    assert completed.model == "fake-model"

    non_stream = chat(
        ChatRequest(prompt="hi"),
        llm=ScriptedChatModel(responses=[response]),
    )
    assert completed.content == non_stream.content
    assert completed.finish_reason == non_stream.finish_reason
    assert completed.usage == non_stream.usage


def test_astream_chat_parity() -> None:
    response = make_ai_message(
        "async stream text", usage=(2, 3), finish_reason="stop", model_name="fake-model"
    )

    async def _consume() -> list[Any]:
        model = ScriptedChatModel(responses=[response], stream_chunk_size=3)
        return [event async for event in astream_chat(ChatRequest(prompt="hi"), llm=model)]

    events = asyncio.run(_consume())
    deltas = [e.text for e in events if isinstance(e, TextDeltaEvent)]
    assert "".join(deltas) == "async stream text"
    assert isinstance(events[-1], ChatCompletedEvent)
    assert events[-1].response.usage is not None
    assert events[-1].response.usage.total_tokens == 5


def test_stream_chat_rejects_unsupported_capability_before_output() -> None:
    caps = ProviderCapabilities(
        provider_id="no-stream",
        supported=True,
        supports_tool_calling=True,
        supports_structured_output=True,
        supports_streaming=False,
        supports_timeout=True,
    )
    model = ScriptedChatModel(responses=[make_ai_message("never")])
    with pytest.raises(LLMUnsupportedCapabilityError) as excinfo:
        list(
            stream_chat(
                ChatRequest(prompt="hi"), llm=model, capabilities=caps
            )
        )
    assert "no-stream" in str(excinfo.value)
    assert model.recorded_inputs == []

    async def _consume() -> None:
        model2 = ScriptedChatModel(responses=[make_ai_message("never")])
        with pytest.raises(LLMUnsupportedCapabilityError):
            async for _ in astream_chat(
                ChatRequest(prompt="hi"), llm=model2, capabilities=caps
            ):
                raise AssertionError("should not emit events")
        assert model2.recorded_inputs == []

    asyncio.run(_consume())


def test_stream_chat_timeout_error_mapping_and_close_cleanup() -> None:
    timeout_model = ScriptedChatModel(errors=[TimeoutError("secret detail")])
    with pytest.raises(LLMTimeoutError) as excinfo:
        list(stream_chat(ChatRequest(prompt="hi"), llm=timeout_model))
    assert "secret" not in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, TimeoutError)

    model = ScriptedChatModel(
        responses=[make_ai_message("abcdefgh")], stream_chunk_size=2
    )
    generator: Any = stream_chat(ChatRequest(prompt="hi"), llm=model)
    first = next(generator)
    assert isinstance(first, TextDeltaEvent)
    generator.close()
    assert list(generator) == []


def test_stream_chat_async_cancel_raises_typed_error() -> None:
    model = ScriptedChatModel(
        responses=[make_ai_message("slow stream")], async_delay_seconds=0.5
    )

    async def _consume() -> None:
        async def _runner() -> list[Any]:
            return [event async for event in astream_chat(ChatRequest(prompt="hi"), llm=model)]

        task = asyncio.create_task(_runner())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(LLMCancelledError):
            await task

    started = time.perf_counter()
    asyncio.run(_consume())
    assert time.perf_counter() - started < 0.4


def test_agent_stream_tool_and_text_events_match_run() -> None:
    responses = [
        make_ai_message(
            "",
            tool_calls=[{"name": "lookup", "args": {"key": "a"}, "id": "c1"}],
            finish_reason="tool_calls",
            usage=(10, 2),
        ),
        make_ai_message("final answer", usage=(20, 3), finish_reason="stop"),
    ]
    stream_service = AgentService(
        system_prompt="sys", tools=[lookup], llm=ScriptedChatModel(responses=list(responses), stream_chunk_size=3)
    )
    events = list(stream_service.stream(ChatRequest(prompt="hi")))
    types = [type(event).__name__ for event in events]
    assert "ToolStartEvent" in types and "ToolResultEvent" in types
    start = next(event for event in events if isinstance(event, ToolStartEvent))
    assert start.tool_name == "lookup"
    assert start.tool_call_id == "c1"
    assert start.arguments_summary == '{"key": "a"}'
    result_event = next(event for event in events if isinstance(event, ToolResultEvent))
    assert result_event.tool_name == "lookup"
    assert result_event.tool_call_id == "c1"
    assert result_event.status == "success"
    assert result_event.content_summary == "value:a"
    assert result_event.error_category is None
    text = "".join(event.text for event in events if isinstance(event, TextDeltaEvent))
    assert text == "final answer"
    assert isinstance(events[-1], AgentCompletedEvent)
    streamed = events[-1].response
    assert streamed.content == "final answer"
    assert streamed.usage is not None and streamed.usage.total_tokens == 35
    assert len(streamed.tool_calls) == 1
    assert streamed.tool_calls[0].tool_call_id == "c1"

    run_service = AgentService(
        system_prompt="sys", tools=[lookup], llm=ScriptedChatModel(responses=list(responses))
    )
    non_stream = run_service.run(ChatRequest(prompt="hi"))
    assert streamed.content == non_stream.content
    assert streamed.usage == non_stream.usage
    assert [
        record.model_dump(exclude={"duration_ms"}) for record in streamed.tool_calls
    ] == [
        record.model_dump(exclude={"duration_ms"}) for record in non_stream.tool_calls
    ]


def test_agent_stream_tool_error_event_sanitized_and_continues() -> None:
    model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[{"name": "failing_lookup", "args": {"key": "a"}, "id": "c1"}],
                finish_reason="tool_calls",
            ),
            make_ai_message("recovered", finish_reason="stop"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=[failing_lookup], llm=model)
    events = list(service.stream(ChatRequest(prompt="hi")))
    result_event = next(event for event in events if isinstance(event, ToolResultEvent))
    assert result_event.status == "error"
    assert result_event.error_category is LLMErrorCategory.TOOL
    assert "secret" not in result_event.content_summary
    assert isinstance(events[-1], AgentCompletedEvent)
    assert events[-1].response.content == "recovered"
    assert events[-1].response.tool_calls[0].status == "error"


def test_agent_stream_approval_required_event_and_resume() -> None:
    calls: list[str] = []

    @tool
    def mutate(key: str) -> str:
        """Mutate."""
        calls.append(key)
        return f"mutated:{key}"

    mutate = declare_tool(mutate, side_effect=True)
    model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[{"name": "mutate", "args": {"key": "b"}, "id": "c1"}],
                finish_reason="tool_calls",
            ),
            make_ai_message("done after approval"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=[mutate], llm=model)
    events = list(service.stream(ChatRequest(prompt="mutate"), session_id="s1"))
    assert isinstance(events[-1], ApprovalRequiredEvent)
    assert not any(isinstance(event, AgentCompletedEvent) for event in events)
    assert not any(isinstance(event, ToolStartEvent) for event in events)
    pending = events[-1].pending_approvals
    assert [p.tool_call_id for p in pending] == ["c1"]
    assert calls == []
    resumed = service.resume(
        "s1", [ApprovalDecision(tool_call_id="c1", decision="approve")]
    )
    assert resumed.status == "completed"
    assert resumed.content == "done after approval"
    assert calls == ["b"]
    assert resumed.tool_calls[0].status == "success"


def test_async_arun_aresume_parity_and_stream() -> None:
    calls: list[str] = []

    @tool
    def mutate(key: str) -> str:
        """Mutate."""
        calls.append(key)
        return f"mutated:{key}"

    mutate = declare_tool(mutate, side_effect=True)

    async def _scenario() -> tuple[Any, Any, list[Any]]:
        model = ScriptedChatModel(
            responses=[
                make_ai_message(
                    "",
                    tool_calls=[{"name": "mutate", "args": {"key": "a"}, "id": "c1"}],
                    finish_reason="tool_calls",
                ),
                make_ai_message("async done"),
            ]
        )
        service = AgentService(system_prompt="sys", tools=[mutate], llm=model)
        awaiting = await service.arun(ChatRequest(prompt="mutate"), session_id="s1")
        resumed = await service.aresume(
            "s1", [ApprovalDecision(tool_call_id="c1", decision="approve")]
        )
        stream_model = ScriptedChatModel(
            responses=[
                make_ai_message(
                    "",
                    tool_calls=[{"name": "lookup", "args": {"key": "k"}, "id": "c9"}],
                    finish_reason="tool_calls",
                ),
                make_ai_message("stream done"),
            ]
        )
        stream_service = AgentService(
            system_prompt="sys", tools=[lookup], llm=stream_model
        )
        events = [
            event
            async for event in stream_service.astream(ChatRequest(prompt="hi"))
        ]
        return awaiting, resumed, events

    awaiting, resumed, events = asyncio.run(_scenario())
    assert awaiting.status == "awaiting_approval"
    assert resumed.status == "completed"
    assert resumed.content == "async done"
    assert calls == ["a"]
    assert isinstance(events[-1], AgentCompletedEvent)
    assert events[-1].response.content == "stream done"
    assert any(isinstance(e, ToolStartEvent) for e in events)
    assert any(isinstance(e, ToolResultEvent) for e in events)


def test_async_event_loop_not_blocked_by_sync_fake() -> None:
    model = ScriptedChatModel(
        responses=[make_ai_message("blocked ok")],
        block_on_generate=True,
        block_seconds=0.2,
    )
    service = AgentService(system_prompt="sys", llm=model)

    async def _scenario() -> tuple[float, float]:
        tick_time: list[float] = []

        async def _ticker() -> None:
            await asyncio.sleep(0.02)
            tick_time.append(time.perf_counter())

        started = time.perf_counter()
        result, _ = await asyncio.gather(service.arun(ChatRequest(prompt="hi")), _ticker())
        assert result.content == "blocked ok"
        return tick_time[0] - started, time.perf_counter() - started

    tick_delay, total = asyncio.run(_scenario())
    assert tick_delay < 0.15
    assert total >= 0.18


def test_async_agent_cancel_and_session_release() -> None:
    model = ScriptedChatModel(
        responses=[make_ai_message("never")], async_delay_seconds=0.5
    )
    service = AgentService(system_prompt="sys", llm=model)

    async def _scenario() -> None:
        task = asyncio.create_task(
            service.arun(ChatRequest(prompt="slow"), session_id="s1")
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(LLMCancelledError):
            await task
        model.async_delay_seconds = 0.0
        model.index = 0
        result = await service.arun(ChatRequest(prompt="fast"), session_id="s1")
        assert result.content == "never"

    asyncio.run(_scenario())


def test_async_agent_stream_cancel() -> None:
    model = ScriptedChatModel(
        responses=[make_ai_message("slow stream text")], async_delay_seconds=0.5
    )
    service = AgentService(system_prompt="sys", llm=model)

    async def _consume() -> list[Any]:
        return [event async for event in service.astream(ChatRequest(prompt="hi"))]

    async def _scenario() -> None:
        task = asyncio.create_task(_consume())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(LLMCancelledError):
            await task

    started = time.perf_counter()
    asyncio.run(_scenario())
    assert time.perf_counter() - started < 0.4


def test_agent_stream_rejects_unsupported_streaming_capability() -> None:
    caps = ProviderCapabilities(
        provider_id="nostream",
        supported=True,
        supports_tool_calling=True,
        supports_structured_output=True,
        supports_streaming=False,
        supports_timeout=True,
    )

    def _run_sync() -> None:
        model = ScriptedChatModel(responses=[make_ai_message("never")])
        service = AgentService(system_prompt="sys", llm=model, capabilities=caps)
        with pytest.raises(LLMUnsupportedCapabilityError) as excinfo:
            list(service.stream(ChatRequest(prompt="hi")))
        assert "nostream" in str(excinfo.value)
        assert model.recorded_inputs == []

    _run_sync()

    async def _run_async() -> None:
        model = ScriptedChatModel(responses=[make_ai_message("never")])
        service = AgentService(system_prompt="sys", llm=model, capabilities=caps)
        with pytest.raises(LLMUnsupportedCapabilityError):
            async for _ in service.astream(ChatRequest(prompt="hi")):
                raise AssertionError("should not emit events")
        assert model.recorded_inputs == []

    asyncio.run(_run_async())


def test_stream_chat_mid_stream_failure_has_no_partial_success_event() -> None:
    model = ScriptedChatModel(
        responses=[make_ai_message("abcdefgh")],
        stream_chunk_size=2,
        stream_fail_after_chunks=1,
        stream_error=RuntimeError("connection dropped"),
    )
    events: list[Any] = []
    with pytest.raises(Exception):
        for event in stream_chat(ChatRequest(prompt="hi"), llm=model):
            events.append(event)
    assert events and all(isinstance(event, TextDeltaEvent) for event in events)
    assert not any(isinstance(event, ChatCompletedEvent) for event in events)


def test_agent_stream_response_model_and_structured_text_coexist() -> None:
    from pydantic import BaseModel, Field

    class Person(BaseModel):
        name: str = Field(description="name")
        age: int = Field(ge=0, description="age")

    model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[
                    {"name": "Person", "args": {"name": "Alice", "age": 30}, "id": "s1"}
                ],
                finish_reason="tool_calls",
            ),
        ]
    )
    service = AgentService(
        system_prompt="sys", llm=model, response_model=Person
    )
    events = list(service.stream(ChatRequest(prompt="give person")))
    assert isinstance(events[-1], AgentCompletedEvent)
    response = events[-1].response
    assert response.structured_output == Person(name="Alice", age=30)
    assert response.content == ""
    assert response.tool_calls == []
    assert not any(isinstance(event, ToolStartEvent) for event in events)


def test_agent_stream_multiple_tools_paired_by_call_id() -> None:
    @tool
    def second_lookup(key: str) -> str:
        """Second read-only lookup."""
        return f"second:{key}"

    second_lookup = declare_tool(second_lookup, side_effect=False)
    model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[
                    {"name": "lookup", "args": {"key": "a"}, "id": "c1"},
                    {"name": "second_lookup", "args": {"key": "b"}, "id": "c2"},
                ],
                finish_reason="tool_calls",
            ),
            make_ai_message("done both"),
        ]
    )
    service = AgentService(
        system_prompt="sys", tools=[lookup, second_lookup], llm=model
    )
    events = list(service.stream(ChatRequest(prompt="two")))
    starts = [event for event in events if isinstance(event, ToolStartEvent)]
    results = [event for event in events if isinstance(event, ToolResultEvent)]
    assert [start.tool_call_id for start in starts] == ["c1", "c2"]
    assert [result.tool_call_id for result in results] == ["c1", "c2"]
    assert [result.tool_name for result in results] == ["lookup", "second_lookup"]
    assert all(result.status == "success" for result in results)
    assert isinstance(events[-1], AgentCompletedEvent)
    assert events[-1].response.content == "done both"

def test_astream_chat_wrapper_propagates_aclose_to_inner_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from maple.llm import client as client_module

    closed = {"value": False}

    async def _inner(
        request: ChatRequest,
        llm: Any = None,
        callbacks: Any = None,
        *,
        settings: Any = None,
        registry: Any = None,
        capabilities: Any = None,
    ) -> Any:
        _ = (request, llm, callbacks, settings, registry, capabilities)
        try:
            yield TextDeltaEvent(text="first")
            yield TextDeltaEvent(text="second")
        finally:
            closed["value"] = True

    monkeypatch.setattr(client_module._DEFAULT_CLIENT, "astream_chat", _inner)

    async def _scenario() -> None:
        stream: Any = client_module.astream_chat(ChatRequest(prompt="hi"))
        first = await stream.__anext__()
        assert isinstance(first, TextDeltaEvent)
        await stream.aclose()

    asyncio.run(_scenario())
    assert closed["value"] is True
