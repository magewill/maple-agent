from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any

import pytest
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from maple.llm.agent import AgentService
from maple.llm.client import chat, chat_structured, stream_chat
from maple.llm.contracts import (
    ApprovalDecision,
    ChatRequest,
    SessionState,
)
from maple.llm.errors import (
    LLMCancelledError,
    LLMErrorCategory,
    LLMTimeoutError,
    LLMTracingError,
)
from maple.llm.session import InMemorySessionStore
from maple.llm.tools.registry import ToolRegistry, declare_tool
from maple.llm.tracing import (
    build_callbacks,
    check_tracing_auth,
    flush_tracing,
    is_content_tracing_enabled,
    is_tracing_enabled,
    redact_trace_value,
    trace,
    trace_content_output,
    trace_messages_payload,
    trace_structured_payload,
)

from llm_fakes import ScriptedChatModel, StructuredScriptedModel, make_ai_message


class _Person(BaseModel):
    name: str = Field(description="name")
    age: int = Field(ge=0, description="age")


@tool
def lookup(key: str) -> str:
    """Look up."""
    return f"value:{key}"


lookup = declare_tool(lookup, side_effect=False)


@tool
def mutate(key: str) -> str:
    """Mutate."""
    return f"mutated:{key}"


mutate = declare_tool(mutate, side_effect=True)


class _FakeObservation:
    def __init__(self) -> None:
        self.updates: list[dict[str, Any]] = []

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.flushed = 0
        self.observations: list[_FakeObservation] = []

    def start_as_current_observation(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        observation = _FakeObservation()
        self.observations.append(observation)

        @contextmanager
        def _cm() -> Generator[_FakeObservation, None, None]:
            yield observation

        return _cm()

    def flush(self) -> None:
        self.flushed += 1

    def auth_check(self) -> bool:
        return True


def _record_fake_trace(records: list[dict[str, Any]]) -> Any:
    @contextmanager
    def _fake_trace(
        name: str, input: Any = None, **kwargs: Any
    ) -> Generator[_FakeObservation, None, None]:
        observation = _FakeObservation()
        record = {
            "name": name,
            "input": input,
            "metadata": kwargs.get("metadata"),
            "observation": observation,
        }
        records.append(record)
        try:
            yield observation
        except Exception as exc:
            record["error"] = type(exc).__name__
            raise

    return _fake_trace


def test_tracing_disabled_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert is_tracing_enabled() is False
    assert is_content_tracing_enabled() is False
    assert build_callbacks() == []
    with trace("noop", input="x") as observation:
        assert observation is None
    flush_tracing()
    assert check_tracing_auth() is False


def test_tracing_enabled_and_callback_merge(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    assert is_tracing_enabled() is True
    sentinel = object()
    monkeypatch.setattr("maple.llm.tracing.get_langfuse_handler", lambda: sentinel)
    custom = object()
    assert build_callbacks([custom]) == [custom, sentinel]


def test_content_policy_and_redaction_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-super-secret-value")
    assert is_content_tracing_enabled() is False
    messages = [
        make_ai_message("my content sk-super-secret-value token=abc"),
    ]
    payload = trace_messages_payload(messages, extra={"api_key": "sk-super-secret-value"})
    assert payload["message_count"] == 1
    assert "messages" not in payload
    assert "sk-super-secret-value" not in str(payload)
    output = trace_content_output("secret sk-super-secret-value")
    assert output == {"content_length": 28}
    structured = trace_structured_payload(_Person(name="sk-super-secret-value", age=1))
    assert structured == {"output_recorded": False}
    assert redact_trace_value("token=abc sk-super-secret-value") == (
        "token=[REDACTED] [REDACTED]"
    )

    monkeypatch.setenv("LLM_TRACE_CONTENT", "true")
    assert is_content_tracing_enabled() is True
    payload_enabled = trace_messages_payload(
        messages, extra={"api_key": "sk-super-secret-value"}
    )
    assert "messages" in payload_enabled
    text = str(payload_enabled)
    assert "sk-super-secret-value" not in text
    assert "[REDACTED]" in text
    assert payload_enabled["api_key"] == "[REDACTED]"
    output_enabled = trace_content_output(
        "content sk-super-secret-value", extra={"status": "success"}
    )
    assert "sk-super-secret-value" not in str(output_enabled)
    assert "[REDACTED]" in output_enabled["content"]
    structured_enabled = trace_structured_payload(
        _Person(name="sk-super-secret-value", age=1)
    )
    assert structured_enabled["output_recorded"] is True
    assert "sk-super-secret-value" not in str(structured_enabled)
    assert "[REDACTED]" in str(structured_enabled)


def test_check_tracing_auth_typed_error_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")

    class _AuthFailClient:
        def auth_check(self) -> bool:
            raise RuntimeError("secret auth detail pk-test")

    monkeypatch.setattr("langfuse.get_client", lambda: _AuthFailClient())
    with pytest.raises(LLMTracingError) as excinfo:
        check_tracing_auth()
    assert "secret auth detail" not in str(excinfo.value)
    assert "pk-test" not in str(excinfo.value)
    assert excinfo.value.category is LLMErrorCategory.OBSERVABILITY
    assert excinfo.value.retryable is False
    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_trace_context_records_safe_metadata_and_error_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-secret-value")
    fake_client = _FakeClient()
    monkeypatch.setattr("maple.llm.tracing.is_tracing_enabled", lambda: True)
    monkeypatch.setattr("langfuse.get_client", lambda: fake_client)

    with trace(
        "op",
        input={"text": "contains sk-secret-value token=abc"},
        metadata={"operation": "chat", "api_key": "sk-secret-value"},
    ):
        pass
    call = fake_client.calls[0]
    assert call["name"] == "op"
    assert "sk-secret-value" not in str(call["input"])
    assert "[REDACTED]" in str(call["input"])
    assert call["metadata"]["api_key"] == "[REDACTED]"

    with pytest.raises(LLMTimeoutError):
        with trace("op-fail", input={"x": 1}):
            raise LLMTimeoutError("超时 sk-secret-value")
    error_obs = fake_client.observations[-1]
    error_update = error_obs.updates[-1]
    assert error_update["level"] == "ERROR"
    assert "sk-secret-value" not in error_update["status_message"]
    assert error_update["metadata"]["status"] == "error"
    assert error_update["metadata"]["error_category"] == "timeout"
    assert error_update["metadata"]["retryable"] is True

    with pytest.raises(LLMCancelledError):
        with trace("op-cancel", input={"x": 1}):
            raise LLMCancelledError("取消")
    cancel_obs = fake_client.observations[-1]
    cancel_update = cancel_obs.updates[-1]
    assert cancel_update["level"] == "WARNING"
    assert cancel_update["metadata"]["status"] == "cancelled"
    assert cancel_update["metadata"]["error_category"] == "cancelled"

    flush_tracing()
    assert fake_client.flushed == 1


def test_caller_spans_safe_metadata_default_and_content_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[dict[str, Any]] = []
    fake_trace = _record_fake_trace(records)
    monkeypatch.setattr("maple.llm.client.trace", fake_trace)
    monkeypatch.setattr("maple.llm.agent.trace", fake_trace)
    monkeypatch.setattr("maple.llm.tools.registry.trace", fake_trace)
    monkeypatch.setenv("LLM_API_KEY", "sk-secret-value")
    monkeypatch.delenv("LLM_TRACE_CONTENT", raising=False)

    model = ScriptedChatModel(
        responses=[
            make_ai_message("answer secret", usage=(3, 4), finish_reason="stop")
        ]
    )
    response = chat(
        ChatRequest(prompt="question sk-secret-value"), llm=model
    )
    assert response.content == "answer secret"
    chat_record = records[-1]
    assert chat_record["name"] == "chat"
    assert chat_record["metadata"]["operation"] == "chat"
    assert chat_record["input"]["message_count"] == 1
    assert "messages" not in chat_record["input"]
    chat_output = chat_record["observation"].updates[-1]["output"]
    assert "content" not in chat_output
    assert "sk-secret-value" not in str(chat_record)
    assert "answer secret" not in str(chat_record)

    structured_model = StructuredScriptedModel(
        structured_response=_Person(name="Alice", age=20)
    )
    result = chat_structured(
        ChatRequest(prompt="give person"), _Person, llm=structured_model
    )
    assert result.name == "Alice"
    structured_record = records[-1]
    assert structured_record["name"] == "chat_structured"
    assert structured_record["metadata"]["operation"] == "chat_structured"
    assert "messages" not in structured_record["input"]
    output = structured_record["observation"].updates[-1]["output"]
    assert output["output_recorded"] is False
    assert "Alice" not in str(structured_record["observation"].updates)

    registry = ToolRegistry([lookup])
    tool_result = registry.invoke("lookup", {"key": "sk-secret-value"})
    assert tool_result.content == "value:sk-secret-value"
    tool_record = records[-1]
    assert tool_record["name"] == "tool_call"
    assert tool_record["metadata"] == {"operation": "tool_call", "tool_name": "lookup"}
    assert "arguments_summary" not in tool_record["input"]
    tool_output = tool_record["observation"].updates[-1]["output"]
    assert "result_summary" not in tool_output
    assert "sk-secret-value" not in str(tool_record)

    stream_model = ScriptedChatModel(
        responses=[make_ai_message("stream answer", usage=(1, 1))]
    )
    events = list(stream_chat(ChatRequest(prompt="stream q"), llm=stream_model))
    assert events
    stream_record = records[-1]
    assert stream_record["name"] == "chat"
    assert stream_record["metadata"]["operation"] == "chat"
    assert stream_record["metadata"]["streaming"] is True
    assert "messages" not in stream_record["input"]

    agent_model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[{"name": "lookup", "args": {"key": "sk-secret-value"}, "id": "c1"}],
                finish_reason="tool_calls",
            ),
            make_ai_message("agent answer", usage=(2, 3), finish_reason="stop"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=[lookup], llm=agent_model)
    agent_response = service.run(ChatRequest(prompt="agent q"), session_id="s1")
    assert agent_response.content == "agent answer"
    agent_run_records = [
        record for record in records if record["name"] == "agent.run"
    ]
    assert agent_run_records
    run_record = agent_run_records[-1]
    assert run_record["metadata"]["operation"] == "agent.run"
    assert run_record["metadata"]["session_id"] == "s1"
    assert "messages" not in run_record["input"]
    run_output = run_record["observation"].updates[-1]["output"]
    assert run_output["status"] == "completed"
    assert run_output["tool_call_count"] == 1
    assert run_output["tool_names"] == ["lookup"]
    assert "content" not in run_output
    assert "sk-secret-value" not in str(records)

    approve_model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[{"name": "mutate", "args": {"key": "sk-secret-value"}, "id": "c1"}],
                finish_reason="tool_calls",
            ),
            make_ai_message("approved done"),
        ]
    )
    approve_service = AgentService(
        system_prompt="sys",
        tools=[mutate],
        llm=approve_model,
        session_store=InMemorySessionStore(),
    )
    awaiting = approve_service.run(
        ChatRequest(prompt="mutate q"), session_id="s2"
    )
    assert awaiting.status == "awaiting_approval"
    awaiting_record = [
        record for record in records if record["name"] == "agent.run"
    ][-1]
    awaiting_output = awaiting_record["observation"].updates[-1]["output"]
    assert awaiting_output["status"] == "awaiting_approval"
    assert awaiting_output["pending_approval_count"] == 1
    resumed = approve_service.resume(
        "s2", [ApprovalDecision(tool_call_id="c1", decision="approve")]
    )
    assert resumed.status == "completed"
    resume_record = [record for record in records if record["name"] == "agent.resume"][-1]
    assert resume_record["metadata"]["operation"] == "agent.resume"
    assert resume_record["metadata"]["session_id"] == "s2"
    assert resume_record["input"]["approved_count"] == 1
    assert resume_record["input"]["rejected_count"] == 0
    assert "sk-secret-value" not in str(records)


def test_content_enabled_trace_redacts_secrets_for_callers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[dict[str, Any]] = []
    fake_trace = _record_fake_trace(records)
    monkeypatch.setattr("maple.llm.client.trace", fake_trace)
    monkeypatch.setattr("maple.llm.tools.registry.trace", fake_trace)
    monkeypatch.setenv("LLM_API_KEY", "sk-secret-value")
    monkeypatch.setenv("LLM_TRACE_CONTENT", "true")

    model = ScriptedChatModel(
        responses=[make_ai_message("reply sk-secret-value", usage=(1, 2))]
    )
    chat(ChatRequest(prompt="prompt sk-secret-value"), llm=model)
    chat_record = records[-1]
    assert "sk-secret-value" not in str(chat_record["input"])
    assert "sk-secret-value" not in str(chat_record["observation"].updates)
    assert "[REDACTED]" in str(chat_record["input"])

    registry = ToolRegistry([lookup])
    registry.invoke("lookup", {"key": "sk-secret-value"})
    tool_record = records[-1]
    assert "arguments_summary" in tool_record["input"]
    assert "sk-secret-value" not in str(tool_record["input"])
    assert "sk-secret-value" not in str(tool_record["observation"].updates)
    assert "[REDACTED]" in str(tool_record["input"])


def test_session_state_and_trace_types_smoke() -> None:
    state = SessionState(session_id="s")
    assert state.pending_approvals == []
    _ = (Sequence, trace_messages_payload, trace_content_output)


def test_tracing_sdk_failures_degrade_without_breaking_chat_or_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-secret-value")
    monkeypatch.setattr("maple.llm.tracing.is_tracing_enabled", lambda: True)

    class _BadSdkClient:
        def start_as_current_observation(self, **kwargs: Any) -> Any:
            _ = kwargs
            raise RuntimeError("sdk init failure sk-secret-value")

        def flush(self) -> None:
            raise RuntimeError("sdk flush failure sk-secret-value")

    monkeypatch.setattr("langfuse.get_client", lambda: _BadSdkClient())
    model = ScriptedChatModel(responses=[make_ai_message("degraded ok")])
    response = chat(ChatRequest(prompt="hi"), llm=model)
    assert response.content == "degraded ok"
    with trace("noop-safely", input={"x": 1}) as observation:
        assert observation is None
    flush_tracing()


def test_redaction_covers_short_secrets_urls_and_mapping_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "abc")
    monkeypatch.setenv("LLM_TRACE_CONTENT", "true")
    assert redact_trace_value("value abc xyz") == "value [REDACTED] xyz"
    assert redact_trace_value(
        "postgres://user:hunter2@db.example:5432/prod"
    ) == "postgres://user:[REDACTED]@db.example:5432/prod"
    redacted = redact_trace_value(
        {"api_key": "raw", "nested": {"token": "raw2"}, "safe": "abc"}
    )
    assert isinstance(redacted, dict)
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["nested"] == {"token": "[REDACTED]"}
    assert redacted["safe"] == "[REDACTED]"


def test_agent_response_and_approval_summaries_redact_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-secret-value")
    agent_model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[
                    {
                        "name": "lookup",
                        "args": {"key": "sk-secret-value"},
                        "id": "c1",
                    }
                ],
                finish_reason="tool_calls",
            ),
            make_ai_message("done"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=[lookup], llm=agent_model)
    response = service.run(ChatRequest(prompt="hi"))
    record = response.tool_calls[0]
    assert "sk-secret-value" not in record.arguments_summary
    assert "[REDACTED]" in record.arguments_summary
    assert record.result_summary is not None
    assert "sk-secret-value" not in record.result_summary
    assert "[REDACTED]" in record.result_summary

    approve_model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[
                    {
                        "name": "mutate",
                        "args": {"key": "sk-secret-value"},
                        "id": "c2",
                    }
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    approve_service = AgentService(
        system_prompt="sys", tools=[mutate], llm=approve_model
    )
    awaiting = approve_service.run(ChatRequest(prompt="mutate"), session_id="s1")
    pending = awaiting.pending_approvals[0]
    assert "sk-secret-value" not in pending.arguments_summary
    assert "[REDACTED]" in pending.arguments_summary


def test_caller_trace_outputs_include_duration_usage_and_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[dict[str, Any]] = []
    fake_trace = _record_fake_trace(records)
    monkeypatch.setattr("maple.llm.client.trace", fake_trace)
    monkeypatch.setattr("maple.llm.agent.trace", fake_trace)
    monkeypatch.setattr("maple.llm.tools.registry.trace", fake_trace)

    model = ScriptedChatModel(
        responses=[make_ai_message("hi", usage=(3, 4), finish_reason="stop")]
    )
    chat(ChatRequest(prompt="hi"), llm=model)
    output = records[-1]["observation"].updates[-1]["output"]
    assert output["duration_ms"] >= 0
    assert output["usage"] == {
        "input_tokens": 3,
        "output_tokens": 4,
        "total_tokens": 7,
    }

    agent_model = ScriptedChatModel(
        responses=[make_ai_message("agent ok", usage=(5, 6), finish_reason="stop")]
    )
    service = AgentService(system_prompt="sys", llm=agent_model)
    service.run(ChatRequest(prompt="hi"))
    agent_output = records[-1]["observation"].updates[-1]["output"]
    assert agent_output["duration_ms"] >= 0
    assert agent_output["usage"]["total_tokens"] == 11


def test_approval_validation_failure_creates_resume_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from maple.llm.contracts import ToolPolicy  # noqa: F401

    records: list[dict[str, Any]] = []
    fake_trace = _record_fake_trace(records)
    monkeypatch.setattr("maple.llm.agent.trace", fake_trace)
    approve_model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[
                    {"name": "mutate", "args": {"key": "a"}, "id": "c1"}
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    service = AgentService(
        system_prompt="sys", tools=[mutate], llm=approve_model
    )
    awaiting = service.run(ChatRequest(prompt="mutate"), session_id="s1")
    assert awaiting.status == "awaiting_approval"
    count_before = len(records)
    with pytest.raises(Exception):
        service.resume("s1", [])
    assert len(records) == count_before + 1
    assert records[-1]["name"] == "agent.resume"
