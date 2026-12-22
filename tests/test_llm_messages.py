from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from maple.llm.contracts import ChatMessage, ChatRequest
from maple.llm.errors import LLMErrorCategory, LLMValidationError
from maple.llm.messages import (
    deserialize_messages,
    extract_finish_reason,
    extract_model_name,
    extract_tool_call_records,
    message_to_trace,
    messages_to_trace,
    serialize_messages,
    sum_usage,
    to_langchain_messages,
    trim_history,
    usage_from_message,
    usage_from_metadata,
)
from maple.llm.testing import make_ai_message


def test_to_langchain_messages_with_system_prompt_and_history() -> None:
    request = ChatRequest(
        prompt="现在",
        system_prompt="系统",
        history=[
            ChatMessage(role="user", content="之前"),
            ChatMessage(role="assistant", content="回答"),
            ChatMessage(role="system", content="补充"),
        ],
    )
    messages = to_langchain_messages(request)
    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content == "系统"
    assert [m.content for m in messages[1:]] == ["之前", "回答", "补充", "现在"]


def test_trace_serialization_includes_roles_and_tool_fields() -> None:
    ai = AIMessage(content="", tool_calls=[{"name": "t", "args": {"k": "v"}, "id": "c1"}])
    tool = ToolMessage(content="ok", tool_call_id="c1", name="t")
    data = messages_to_trace([HumanMessage(content="hi"), ai, tool])
    assert data[0]["role"] == "user"
    assert data[1]["role"] == "assistant"
    assert data[1]["tool_calls"][0]["id"] == "c1"
    assert data[2]["role"] == "tool"
    assert data[2]["tool_call_id"] == "c1"
    assert data[2]["name"] == "t"
    assert message_to_trace(SystemMessage(content="s"))["role"] == "system"


def test_message_serialization_roundtrip_preserves_tool_calls_and_status() -> None:
    messages = [
        HumanMessage(content="hi"),
        AIMessage(content="", tool_calls=[{"name": "t", "args": {"k": "v"}, "id": "c1"}]),
        ToolMessage(
            content="failed",
            tool_call_id="c1",
            name="t",
            status="error",
            artifact={"error_category": "timeout"},
        ),
        AIMessage(content="done"),
    ]
    payload = serialize_messages(messages)
    restored = deserialize_messages(payload)
    assert [type(m).__name__ for m in restored] == [
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "AIMessage",
    ]
    restored_tool = restored[2]
    assert isinstance(restored_tool, ToolMessage)
    assert restored_tool.tool_call_id == "c1"
    assert restored_tool.status == "error"
    assert restored_tool.artifact == {"error_category": "timeout"}


def test_usage_helpers_partial_and_none() -> None:
    message = make_ai_message("hi", usage=(5, 7))
    usage = usage_from_message(message)
    assert usage is not None
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (5, 7, 12)
    assert usage_from_message(AIMessage(content="x")) is None
    assert sum_usage([AIMessage(content="x"), HumanMessage(content="y")]) is None
    total = sum_usage([message, make_ai_message("again", usage=(1, 2))])
    assert total is not None
    assert (total.input_tokens, total.output_tokens, total.total_tokens) == (6, 9, 15)
    partial_usage = usage_from_metadata({"input_tokens": 3})
    assert partial_usage is not None
    assert partial_usage.input_tokens == 3
    assert partial_usage.output_tokens is None
    assert partial_usage.total_tokens is None
    assert usage_from_metadata({"input_tokens": -1}) is None
    assert usage_from_metadata(None) is None


def test_finish_reason_and_model_name_extraction() -> None:
    message = make_ai_message("x", finish_reason="length", model_name="m1")
    assert extract_finish_reason(message) == "length"
    assert extract_model_name(message) == "m1"
    assert extract_finish_reason(None) is None
    assert extract_model_name(AIMessage(content="x")) is None


def test_extract_tool_call_records_success_error_rejected_and_excluded() -> None:
    messages = [
        HumanMessage(content="do"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "lookup", "args": {"key": "a"}, "id": "c1"},
                {"name": "mutate", "args": {"key": "b"}, "id": "c2"},
                {"name": "reject_me", "args": {}, "id": "c3"},
                {"name": "Person", "args": {"name": "x"}, "id": "c4"},
            ],
        ),
        ToolMessage(content="value:a", tool_call_id="c1", name="lookup", status="success"),
        ToolMessage(
            content=f"工具 mutate 调用失败 {'x' * 300}",
            tool_call_id="c2",
            name="mutate",
            status="error",
            artifact={"error_category": "timeout"},
        ),
        ToolMessage(
            content="User rejected the tool call",
            tool_call_id="c3",
            name="reject_me",
            status="error",
        ),
        ToolMessage(
            content="Returning structured response",
            tool_call_id="c4",
            name="Person",
            status="success",
        ),
    ]
    records = extract_tool_call_records(
        messages,
        rejected_call_ids=frozenset({"c3"}),
        exclude_tool_names=frozenset({"Person"}),
    )
    assert [r.tool_call_id for r in records] == ["c1", "c2", "c3"]
    assert records[0].status == "success"
    assert records[0].error_category is None
    assert records[0].result_summary == "value:a"
    assert records[0].arguments_summary == '{"key": "a"}'
    assert records[1].status == "error"
    assert records[1].error_category is LLMErrorCategory.TIMEOUT
    assert records[1].result_summary is not None and records[1].result_summary.endswith("...")
    assert records[2].status == "rejected"
    assert records[2].error_category is LLMErrorCategory.APPROVAL

    pending = extract_tool_call_records(messages[:2])
    assert [r.status for r in pending] == ["pending_approval"] * 4


def test_trim_history_preserves_current_turn_and_tool_pairs() -> None:
    h1 = HumanMessage(content="h1")
    a1 = AIMessage(content="", tool_calls=[{"name": "t1", "args": {}, "id": "c1"}])
    t1 = ToolMessage(content="r1", tool_call_id="c1", name="t1")
    a2 = AIMessage(content="a2")
    h2 = HumanMessage(content="h2")
    a3 = AIMessage(content="", tool_calls=[{"name": "t2", "args": {}, "id": "c2"}])
    t2 = ToolMessage(content="r2", tool_call_id="c2", name="t2")
    a4 = AIMessage(content="a4")
    history = [h1, a1, t1, a2, h2, a3, t2, a4]

    trimmed = trim_history(history, 5)
    assert [id(m) for m in trimmed] == [id(a2), id(h2), id(a3), id(t2), id(a4)]
    assert not (isinstance(trimmed[0], ToolMessage))

    trimmed_two = trim_history(history, 2)
    assert [type(m).__name__ for m in trimmed_two] == [
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "AIMessage",
    ]

    trimmed_three = trim_history(history, 1)
    assert trimmed_three == trimmed_two


def test_trim_history_keeps_or_drops_whole_tool_group() -> None:
    h1 = HumanMessage(content="h1")
    a1 = AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "c1"}])
    t1 = ToolMessage(content="r1", tool_call_id="c1", name="t")
    h2 = HumanMessage(content="h2")
    a2 = AIMessage(content="a2")
    history = [h1, a1, t1, h2, a2]
    trimmed = trim_history(history, 3)
    assert trimmed == [h2, a2]
    trimmed_big = trim_history(history, 5)
    assert trimmed_big == [h1, a1, t1, h2, a2]
    with pytest.raises(LLMValidationError):
        trim_history(history, 0)
