from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from maple.llm.agent import DEFAULT_MAX_ITERATIONS, AgentService, chat_with_tools
from maple.llm.contracts import (
    ApprovalRequest,
    ChatRequest,
    SessionState,
)
from maple.llm.errors import (
    LLMAgentLimitError,
    LLMCancelledError,
    LLMError,
    LLMSessionError,
    LLMStructuredOutputError,
    LLMValidationError,
)
from maple.llm.session import InMemorySessionStore
from maple.llm.tools.registry import ToolRegistry, declare_tool

from maple.llm.testing import ScriptedChatModel, make_ai_message


class Person(BaseModel):
    name: str = Field(description="name")
    age: int = Field(ge=0, description="age")


@tool
def lookup(key: str) -> str:
    """Look up a key."""
    return f"value:{key}"


_ = declare_tool(lookup, side_effect=False)


def _tool_call_message(name: str, args: dict[str, Any], call_id: str, usage: tuple[int, int] = (10, 2)) -> AIMessage:
    return make_ai_message(
        "",
        tool_calls=[{"name": name, "args": args, "id": call_id}],
        usage=usage,
        finish_reason="tool_calls",
    )


def test_agent_multi_turn_same_session_and_isolation() -> None:
    model = ScriptedChatModel(
        responses=[
            _tool_call_message("lookup", {"key": "a"}, "c1"),
            make_ai_message("first answer", usage=(20, 3)),
            make_ai_message("second answer", usage=(8, 2)),
            make_ai_message("other answer", usage=(1, 1)),
        ]
    )
    store = InMemorySessionStore()
    service = AgentService(
        system_prompt="sys",
        tools=[lookup],
        llm=model,
        session_store=store,
    )
    first = service.run(ChatRequest(prompt="first q"), session_id="s1")
    assert first.content == "first answer"
    assert first.session_id == "s1"
    assert first.status == "completed"
    second = service.run(ChatRequest(prompt="second q"), session_id="s1")
    assert second.content == "second answer"
    other = service.run(ChatRequest(prompt="other q"), session_id="s2")
    assert other.content == "other answer"

    assert len(model.recorded_inputs) == 4
    turn2_messages = model.recorded_inputs[2]
    contents = [str(getattr(m, "content", "")) for m in turn2_messages]
    assert "first q" in contents
    assert "value:a" in contents
    assert "first answer" in contents
    assert "second q" in contents
    assert any(getattr(m, "type", "") == "system" and m.content == "sys" for m in turn2_messages)
    other_messages = model.recorded_inputs[3]
    other_contents = [str(getattr(m, "content", "")) for m in other_messages]
    assert "first answer" not in other_contents
    assert "other q" in other_contents

    state = store.load("s1")
    assert state is not None
    assert state.session_id == "s1"
    assert state.messages


def test_agent_stateless_without_session_id() -> None:
    model = ScriptedChatModel(
        responses=[
            make_ai_message("one"),
            make_ai_message("two"),
        ]
    )
    service = AgentService(system_prompt="sys", llm=model)
    assert service.run(ChatRequest(prompt="first prompt")).content == "one"
    assert service.run(ChatRequest(prompt="second prompt")).content == "two"
    second_messages = model.recorded_inputs[1]
    second_contents = [str(getattr(m, "content", "")) for m in second_messages]
    assert "first prompt" not in second_contents
    assert "one" not in second_contents
    assert "second prompt" in second_contents


def test_agent_tool_records_usage_and_response_fields() -> None:
    model = ScriptedChatModel(
        responses=[
            _tool_call_message("lookup", {"key": "a"}, "c1", usage=(10, 2)),
            make_ai_message("done", usage=(20, 3), finish_reason="stop"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=[lookup], llm=model)
    response = service.run(ChatRequest(prompt="look up a"))
    assert response.content == "done"
    assert response.status == "completed"
    assert response.session_id is None
    assert response.pending_approvals == []
    assert response.finish_reason == "stop"
    assert response.usage is not None
    assert response.usage.input_tokens == 30
    assert response.usage.output_tokens == 5
    assert response.usage.total_tokens == 35
    assert len(response.tool_calls) == 1
    record = response.tool_calls[0]
    assert record.tool_name == "lookup"
    assert record.tool_call_id == "c1"
    assert record.arguments_summary == '{"key": "a"}'
    assert record.status == "success"
    assert record.result_summary == "value:a"
    assert record.error_category is None


def test_agent_structured_output_success_and_invalid() -> None:
    good_model = ScriptedChatModel(
        responses=[
            _tool_call_message("Person", {"name": "Alice", "age": 30}, "s1"),
        ]
    )
    service = AgentService(
        system_prompt="sys",
        llm=good_model,
        response_model=Person,
    )
    response = service.run(ChatRequest(prompt="give person"))
    assert response.structured_output == Person(name="Alice", age=30)
    assert response.content == ""
    assert response.tool_calls == []

    bad_model = ScriptedChatModel(
        responses=[
            _tool_call_message("Person", {"name": "Alice", "age": -1}, "s2"),
            _tool_call_message("Person", {"name": "Alice", "age": -1}, "s3"),
        ]
    )
    bad_service = AgentService(
        system_prompt="sys",
        llm=bad_model,
        response_model=Person,
    )
    with pytest.raises(LLMStructuredOutputError) as excinfo:
        bad_service.run(ChatRequest(prompt="give person"))
    assert "input_value" not in str(excinfo.value)


def test_agent_iteration_limit_typed_error_and_session_remains_usable() -> None:
    loop_calls = [
        _tool_call_message("lookup", {"key": "a"}, f"c{index}")
        for index in range(10)
    ]
    model = ScriptedChatModel(responses=loop_calls)
    service = AgentService(
        system_prompt="sys",
        tools=[lookup],
        llm=model,
        max_iterations=5,
    )
    with pytest.raises(LLMAgentLimitError) as excinfo:
        service.run(ChatRequest(prompt="loop"), session_id="s1")
    assert "5" in str(excinfo.value)
    assert service._session_store.load("s1") is None  # type: ignore[attr-defined]

    model.responses = [make_ai_message("recovered")]
    model.index = 0
    response = service.run(ChatRequest(prompt="again"), session_id="s1")
    assert response.content == "recovered"
    state = service._session_store.load("s1")  # type: ignore[attr-defined]
    assert state is not None


def test_agent_history_trim_bounded_and_no_orphan_tool_messages() -> None:
    model = ScriptedChatModel(
        responses=[
            _tool_call_message("lookup", {"key": "a"}, "c1"),
            make_ai_message("first answer"),
            make_ai_message("second answer"),
            make_ai_message("third answer"),
        ]
    )
    store = InMemorySessionStore()
    service = AgentService(
        system_prompt="sys",
        tools=[lookup],
        llm=model,
        session_store=store,
        history_max_messages=4,
    )
    service.run(ChatRequest(prompt="first q"), session_id="s1")
    service.run(ChatRequest(prompt="second q"), session_id="s1")
    service.run(ChatRequest(prompt="third q"), session_id="s1")
    state = store.load("s1")
    assert state is not None
    assert 1 <= len(state.messages) <= 4
    from maple.llm.messages import deserialize_messages
    from langchain_core.messages import ToolMessage

    messages = deserialize_messages(state.messages)
    assert not isinstance(messages[0], ToolMessage)
    assert any(getattr(m, "content", "") == "third q" for m in messages)
    for index, message in enumerate(messages):
        if isinstance(message, ToolMessage):
            assert any(
                isinstance(previous, AIMessage)
                and any(call.get("id") == message.tool_call_id for call in previous.tool_calls)
                for previous in messages[:index]
            )


def test_agent_session_concurrency_rejected() -> None:
    model = ScriptedChatModel(
        responses=[make_ai_message("slow result")],
        block_on_generate=True,
        block_seconds=0.2,
    )
    service = AgentService(system_prompt="sys", llm=model)
    results: list[Any] = []

    def _worker() -> None:
        results.append(service.run(ChatRequest(prompt="slow"), session_id="s1"))

    thread = threading.Thread(target=_worker)
    thread.start()
    time.sleep(0.05)
    with pytest.raises(LLMSessionError):
        service.run(ChatRequest(prompt="concurrent"), session_id="s1")
    thread.join(timeout=2)
    assert results and results[0].content == "slow result"


def test_agent_custom_session_store_and_validation_errors() -> None:
    saved: dict[str, SessionState] = {}

    class _CustomStore:
        def load(self, session_id: str) -> SessionState | None:
            return saved.get(session_id)

        def save(self, state: SessionState) -> None:
            saved[state.session_id] = state

        def delete(self, session_id: str) -> None:
            saved.pop(session_id, None)

    model = ScriptedChatModel(responses=[make_ai_message("ok")])
    service = AgentService(
        system_prompt="sys",
        llm=model,
        session_store=_CustomStore(),
    )
    assert service.run(ChatRequest(prompt="hi"), session_id="custom").content == "ok"
    assert "custom" in saved

    with pytest.raises(LLMValidationError):
        AgentService(system_prompt="   ", llm=model)
    with pytest.raises(LLMValidationError):
        AgentService(system_prompt="sys", llm=model, max_iterations=0)
    with pytest.raises(LLMValidationError):
        AgentService(system_prompt="sys", llm=model, history_max_messages=0)
    with pytest.raises(LLMValidationError):
        AgentService(system_prompt="sys", llm=model, tool_timeout_seconds=0)
    with pytest.raises(LLMValidationError):
        AgentService(system_prompt="sys", llm=model, session_store=_CustomStore()).run(
            ChatRequest(prompt="x"), session_id="   "
        )
    with pytest.raises(LLMValidationError):
        AgentService(system_prompt="sys", llm=model, response_model=dict)  # type: ignore[arg-type]


def test_chat_with_tools_compat_wrapper_returns_chat_response() -> None:
    model = ScriptedChatModel(
        responses=[
            _tool_call_message("lookup", {"key": "a"}, "c1"),
            make_ai_message("legacy answer", usage=(2, 3), finish_reason="stop"),
        ]
    )
    response = chat_with_tools(
        ChatRequest(prompt="look up"),
        system_prompt="legacy sys",
        tools=[lookup],
        llm=model,
        max_iterations=5,
    )
    assert response.content == "legacy answer"
    assert response.finish_reason == "stop"
    assert response.usage is not None and response.usage.total_tokens == 17
    assert any(
        getattr(m, "type", "") == "system" and m.content == "legacy sys"
        for m in model.recorded_inputs[0]
    )


def test_agent_construction_and_deterministic_defaults() -> None:
    assert DEFAULT_MAX_ITERATIONS == 25
    model = ScriptedChatModel(responses=[make_ai_message("ok")])
    service = AgentService(system_prompt="sys", llm=model)
    assert service._max_iterations == 25  # type: ignore[attr-defined]
    assert service._history_max_messages == 50  # type: ignore[attr-defined]
    assert service._tool_timeout_seconds == 10.0  # type: ignore[attr-defined]


def test_in_memory_session_store_copy_and_delete() -> None:
    store = InMemorySessionStore()
    assert store.load("missing") is None
    state = SessionState(
        session_id="s1",
        messages=[],
        pending_approvals=[
            ApprovalRequest(tool_name="t", tool_call_id="c1", arguments_summary="{}")
        ],
    )
    store.save(state)
    loaded = store.load("s1")
    assert loaded == state
    assert loaded is not state
    store.delete("s1")
    assert store.load("s1") is None
    store.delete("s1")
    with pytest.raises(LLMValidationError):
        store.load("    ")
    _ = (LLMError, HumanMessage, ToolRegistry)


def test_agent_arun_async_parity() -> None:
    model = ScriptedChatModel(responses=[make_ai_message("async ok", usage=(1, 2))])
    service = AgentService(system_prompt="sys", llm=model)
    response = asyncio.run(
        service.arun(ChatRequest(prompt="hi"), session_id="s1")
    )
    assert response.content == "async ok"
    assert response.status == "completed"
    assert response.session_id == "s1"
    assert response.usage is not None and response.usage.total_tokens == 3
    state = service._session_store.load("s1")  # type: ignore[attr-defined]
    assert state is not None and state.pending_approvals == []


def test_agent_arun_cancel_typed_and_releases_session() -> None:
    model = ScriptedChatModel(
        responses=[make_ai_message("slow")], async_delay_seconds=0.4
    )
    service = AgentService(system_prompt="sys", llm=model)

    async def _scenario() -> None:
        task = asyncio.create_task(
            service.arun(ChatRequest(prompt="x"), session_id="s1")
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(LLMCancelledError):
            await task
        model.async_delay_seconds = 0.0
        model.index = 0
        result = await service.arun(ChatRequest(prompt="y"), session_id="s1")
        assert result.content == "slow"

    asyncio.run(_scenario())


def test_agent_constructor_validates_arguments_before_loading_config() -> None:
    with pytest.raises(LLMValidationError):
        AgentService(system_prompt="sys", max_iterations=0)
    with pytest.raises(LLMValidationError):
        AgentService(system_prompt="sys", history_max_messages=0)
    with pytest.raises(LLMValidationError):
        AgentService(system_prompt="sys", tool_timeout_seconds=0)
    with pytest.raises(LLMValidationError):
        AgentService(system_prompt="sys", response_model=dict)  # type: ignore[arg-type]


def test_arun_compiles_agent_off_event_loop_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib
    import threading

    agent_module = importlib.import_module("maple.llm.agent")
    original_create_agent = agent_module.create_agent
    recorded: list[int] = []

    def _recording_create_agent(*args: Any, **kwargs: Any) -> Any:
        recorded.append(threading.get_ident())
        return original_create_agent(*args, **kwargs)

    monkeypatch.setattr(agent_module, "create_agent", _recording_create_agent)
    model = ScriptedChatModel(responses=[make_ai_message("offloop agent")])
    service = AgentService(system_prompt="sys", llm=model)

    async def _scenario() -> tuple[int, Any]:
        loop_thread = threading.get_ident()
        response = await service.arun(ChatRequest(prompt="hi"))
        return loop_thread, response

    loop_thread, response = asyncio.run(_scenario())
    assert response.content == "offloop agent"
    assert recorded and recorded[0] != loop_thread
