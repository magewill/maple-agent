from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from maple.llm.agent import AgentService
from maple.llm.contracts import ChatRequest
from maple.llm.errors import LLMAgentLimitError, LLMValidationError
from maple.llm.testing import (
    AlwaysToolCallChatModel,
    FailingToolError,
    ScriptedChatModel,
    SlowSyncTool,
    StructuredScriptedModel,
    make_ai_message,
    make_tool_call_message,
    make_tool_calls_message,
)
from maple.llm.tools.registry import declare_tool


def test_make_ai_message_includes_usage_and_finish_metadata() -> None:
    message = make_ai_message(
        "hello",
        tool_calls=[{"name": "lookup", "args": {"key": "a"}, "id": "c1"}],
        usage=(3, 4),
        finish_reason="tool_calls",
        model_name="model-x",
    )
    assert message.content == "hello"
    assert message.tool_calls[0]["id"] == "c1"
    assert message.usage_metadata == {
        "input_tokens": 3,
        "output_tokens": 4,
        "total_tokens": 7,
    }
    assert message.response_metadata["finish_reason"] == "tool_calls"
    assert message.response_metadata["model_name"] == "model-x"


def test_scripted_chat_model_bind_sync_async_stream_and_errors() -> None:
    model = ScriptedChatModel(
        responses=[
            make_ai_message("first", usage=(1, 2)),
            make_ai_message(
                "",
                tool_calls=[{"name": "lookup", "args": {"key": "a"}, "id": "c1"}],
                finish_reason="tool_calls",
            ),
        ],
        errors=[None, RuntimeError("scripted failure")],
        stream_chunk_size=2,
    )
    tool_a = object()
    tool_b = object()
    assert model.bind_tools([tool_a, tool_b]) is model
    assert model.bound_tools == [tool_a, tool_b]

    first = model.invoke([HumanMessage(content="q1")])
    assert first.content == "first"
    with pytest.raises(RuntimeError, match="scripted failure"):
        model.invoke([HumanMessage(content="q2")])

    chunks = list(model.stream([HumanMessage(content="q3")]))
    assert chunks
    assert any(chunk.content or chunk.tool_call_chunks for chunk in chunks)

    async def _async_calls() -> Any:
        async_model = ScriptedChatModel(
            responses=[
                make_ai_message("async sequential", usage=(2, 3)),
                make_ai_message(
                    "",
                    tool_calls=[
                        {"name": "lookup", "args": {"key": "b"}, "id": "c2"}
                    ],
                    finish_reason="tool_calls",
                ),
            ],
            stream_chunk_size=3,
        )
        response = await async_model.ainvoke([HumanMessage(content="aq")])
        stream_chunks = [
            chunk async for chunk in async_model.astream([HumanMessage(content="as")])
        ]
        return response, stream_chunks

    response, async_chunks = asyncio.run(_async_calls())
    assert response.content == "async sequential"
    assert async_chunks


def test_scripted_chat_model_stream_failure_injection() -> None:
    model = ScriptedChatModel(
        responses=[make_ai_message("abcdef")],
        stream_chunk_size=2,
        stream_fail_after_chunks=1,
        stream_error=RuntimeError("stream dropped"),
    )
    received = []
    with pytest.raises(RuntimeError, match="stream dropped"):
        for chunk in model.stream([HumanMessage(content="q")]):
            received.append(chunk)
    assert len(received) == 1


def test_structured_scripted_model_success_and_errors() -> None:
    expected = {"answer": "ok"}
    model = StructuredScriptedModel(structured_response=expected)
    runnable = model.with_structured_output(dict)
    assert runnable.invoke("input") == expected
    assert asyncio.run(runnable.ainvoke("input")) == expected
    assert model.structured_calls == [dict]

    invalid = StructuredScriptedModel(structured_error=ValueError("bad shape"))
    with pytest.raises(ValueError, match="bad shape"):
        invalid.with_structured_output(dict).invoke("input")
    with pytest.raises(ValueError, match="bad shape"):
        asyncio.run(invalid.with_structured_output(dict).ainvoke("input"))

    bind_error = StructuredScriptedModel(
        structured_bind_error=NotImplementedError("unsupported")
    )
    with pytest.raises(NotImplementedError, match="unsupported"):
        bind_error.with_structured_output(dict)


def test_always_tool_call_chat_model_repeats_call_with_prefix() -> None:
    model = AlwaysToolCallChatModel(
        tool_name="lookup",
        tool_args={"key": "probe"},
        call_id_prefix="probe",
    )
    first = model.invoke([HumanMessage(content="one")])
    second = asyncio.run(model.ainvoke([HumanMessage(content="two")]))
    assert first.tool_calls == [
        {"name": "lookup", "args": {"key": "probe"}, "id": "probe_0", "type": "tool_call"}
    ]
    assert second.tool_calls == [
        {"name": "lookup", "args": {"key": "probe"}, "id": "probe_1", "type": "tool_call"}
    ]
    _ = [chunk for chunk in model.stream([HumanMessage(content="three")])]
    assert len(model.recorded_inputs) == 3


def test_always_tool_call_chat_model_triggers_agent_limit() -> None:
    @tool
    def lookup(key: str) -> str:
        """Look up a key."""
        return f"value:{key}"

    lookup = declare_tool(lookup, side_effect=False)
    model = AlwaysToolCallChatModel(tool_name="lookup", tool_args={"key": "loop"})
    service = AgentService(
        system_prompt="sys",
        tools=[lookup],
        llm=model,
        max_iterations=1,
    )
    with pytest.raises(LLMAgentLimitError):
        service.run(ChatRequest(prompt="loop"))


def test_slow_sync_tool_and_failing_tool_error_helpers() -> None:
    assert SlowSyncTool.wait(0.0) == "waited"
    error = FailingToolError("boom")
    assert isinstance(error, RuntimeError)


def test_make_tool_call_message_builds_single_tool_call() -> None:
    message = make_tool_call_message(
        "lookup",
        {"key": "a"},
        "c1",
        content="calling",
        usage=(2, 3),
        model_name="model-x",
    )
    assert message.content == "calling"
    assert message.tool_calls == [
        {
            "name": "lookup",
            "args": {"key": "a"},
            "id": "c1",
            "type": "tool_call",
        }
    ]
    assert message.usage_metadata == {
        "input_tokens": 2,
        "output_tokens": 3,
        "total_tokens": 5,
    }
    assert message.response_metadata["finish_reason"] == "tool_calls"
    assert message.response_metadata["model_name"] == "model-x"

    default_id = make_tool_call_message("noop")
    assert default_id.tool_calls[0]["id"] == "call_1"
    assert default_id.tool_calls[0]["args"] == {}


def test_make_tool_calls_message_supports_mappings_tuples_and_defaults() -> None:
    message = make_tool_calls_message(
        [
            {"name": "lookup", "args": {"key": "a"}, "id": "c1"},
            {"name": "mutate", "args": {"key": "b"}},
            ("write", {"key": "c"}, "c3"),
            ("extra", {"key": "d"}),
        ],
        content="multi",
        usage=(1, 4),
    )
    assert message.content == "multi"
    assert [call["name"] for call in message.tool_calls] == [
        "lookup",
        "mutate",
        "write",
        "extra",
    ]
    assert [call["id"] for call in message.tool_calls] == [
        "c1",
        "call_2",
        "c3",
        "call_4",
    ]
    assert message.tool_calls[1]["args"] == {"key": "b"}
    assert message.tool_calls[2]["args"] == {"key": "c"}
    assert message.usage_metadata is not None
    assert message.usage_metadata["total_tokens"] == 5
    assert message.response_metadata["finish_reason"] == "tool_calls"

    with pytest.raises(LLMValidationError):
        make_tool_calls_message([{"name": "", "args": {}}])
    with pytest.raises(LLMValidationError):
        make_tool_calls_message(["bad"])  # type: ignore[list-item]
    with pytest.raises(LLMValidationError):
        make_tool_calls_message([("only-name",)])  # type: ignore[list-item]


def test_make_tool_call_constructors_validation_and_arg_forms() -> None:
    from pydantic import BaseModel

    class _Payload(BaseModel):
        key: str

    single = make_tool_call_message("lookup", _Payload(key="a"), "c1")
    assert single.tool_calls[0]["args"] == {"key": "a"}
    with pytest.raises(LLMValidationError):
        make_tool_call_message(" ", {"key": "a"}, "c1")
    with pytest.raises(LLMValidationError):
        make_tool_call_message("lookup", {"key": "a"}, " ")
    with pytest.raises(LLMValidationError):
        make_tool_call_message("lookup", ["not", "a", "mapping"], "c1")  # type: ignore[arg-type]

    multi = make_tool_calls_message(
        [
            {"name": "lookup", "args": _Payload(key="b"), "call_id": "c9"},
            {"name": "mutate", "args": None, "id": None},
            ("write", {"key": "c"}, ""),
        ]
    )
    assert [call["id"] for call in multi.tool_calls] == ["c9", "call_2", "call_3"]
    assert multi.tool_calls[0]["args"] == {"key": "b"}
    assert multi.tool_calls[1]["args"] == {}
    with pytest.raises(LLMValidationError):
        make_tool_calls_message([{"name": "lookup", "args": ["bad"]}])
    with pytest.raises(LLMValidationError):
        make_tool_calls_message([{"name": "lookup", "args": {}, "id": 123}])
    with pytest.raises(LLMValidationError):
        make_tool_calls_message([])
