from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from pydantic import SecretStr

from maple.llm.agent_conformance import (
    AgentConformanceRunner,
    ConformanceAnswer,
    run_agent_conformance,
)
from maple.llm.config import LLMSettings
from maple.llm.contracts import ProviderCapabilities
from maple.llm.testing import StructuredScriptedModel, make_ai_message


def _tool_call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return make_ai_message(
        "",
        tool_calls=[{"name": name, "args": args, "id": call_id}],
        finish_reason="tool_calls",
    )


def _full_pass_responses() -> list[AIMessage]:
    return [
        make_ai_message("OK"),
        make_ai_message("OK"),
        make_ai_message("Conformance stream sentence."),
        _tool_call("conformance_read", {"key": "probe"}, "c1"),
        make_ai_message("Read done"),
        _tool_call("conformance_write", {"key": "reject-probe"}, "c2"),
        make_ai_message("Rejected done"),
        _tool_call("conformance_write", {"key": "approve-probe"}, "c3"),
        make_ai_message("Approved done"),
        _tool_call("conformance_write", {"key": "stream-probe"}, "c4"),
        make_ai_message("Stream approved done"),
        make_ai_message("Conformance agent stream sentence."),
        _tool_call(
            "ConformanceAnswer",
            {"answer": "ok", "confident": True},
            "s1",
        ),
        make_ai_message("Memory first acknowledged"),
        make_ai_message("Memory second acknowledged"),
        make_ai_message("Isolation alpha acknowledged"),
        make_ai_message("Isolation beta acknowledged"),
    ]


def _full_pass_model() -> StructuredScriptedModel:
    return StructuredScriptedModel(
        responses=_full_pass_responses(),
        structured_response=ConformanceAnswer(answer="ok", confident=True),
        stream_chunk_size=4,
    )


class _FakeAdapter:
    def __init__(self, provider_id: str) -> None:
        self.capabilities = ProviderCapabilities(
            provider_id=provider_id,
            supported=True,
            supports_tool_calling=True,
            supports_structured_output=True,
            supports_streaming=True,
            supports_timeout=True,
        )


class _FakeRegistry:
    def __init__(self, model: StructuredScriptedModel) -> None:
        self._model = model

    def get_adapter(self, provider_id: str) -> _FakeAdapter:
        return _FakeAdapter(provider_id)

    def supported_ids(self) -> list[str]:
        return ["fake-ok"]

    def create_model(self, settings: LLMSettings) -> StructuredScriptedModel:
        _ = settings
        return self._model


class _FakeObservation:
    def update(self, **kwargs: Any) -> None:
        _ = kwargs


class _FakeLangfuseClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def start_as_current_observation(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        observation = _FakeObservation()

        @contextmanager
        def _cm() -> Generator[_FakeObservation, None, None]:
            yield observation

        return _cm()


def test_agent_conformance_full_suite_passes_offline(
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = _full_pass_model()
    report = run_agent_conformance(llm=model)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert report.passed is True
    assert report.failed_names == []
    assert report.model == "StructuredScriptedModel"
    names = [result.name for result in report.results]
    assert names == [
        "llm_client_chat",
        "llm_client_async_chat",
        "llm_client_stream_chat",
        "llm_client_structured_output",
        "llm_client_unsupported_provider",
        "agent_tool_read_only_invocation",
        "agent_tool_policy_narrowing",
        "agent_tool_error_redaction",
        "agent_tool_validation_failure",
        "agent_tool_timeout_retryable",
        "agent_approval_reject",
        "agent_approval_approve_once",
        "agent_approval_stream_interrupt_resume",
        "agent_stream_events",
        "agent_structured_output",
        "agent_session_memory",
        "agent_session_isolation",
        "agent_max_iterations_limit",
        "tracing_callbacks_and_span",
        "tracing_redaction",
    ]
    assert model.index == 17
    tracing_result = next(
        result
        for result in report.results
        if result.name == "tracing_callbacks_and_span"
    )
    assert tracing_result.passed is True
    assert "跳过" in tracing_result.message
    assert all(result.message for result in report.results)


def test_agent_conformance_isolates_single_check_failure_and_redacts_error() -> None:
    class _IsolatingRunner(AgentConformanceRunner):
        def __init__(self) -> None:
            super().__init__(
                llm=StructuredScriptedModel(
                    responses=_full_pass_responses()[2:],
                    structured_response=ConformanceAnswer(
                        answer="ok", confident=True
                    ),
                    stream_chunk_size=4,
                )
            )
            self.async_check_ran = False

        def _check_llm_chat(self, context: Any) -> str:
            _ = context
            raise RuntimeError("boom token=topsecret")

        def _check_llm_async_chat(self, context: Any) -> str:
            _ = context
            self.async_check_ran = True
            return "forced pass"

    runner = _IsolatingRunner()
    report = runner.run()
    assert runner.async_check_ran is True
    assert report.passed is False
    assert report.failed_names == ["llm_client_chat"]
    assert len(report.results) == 20
    failed = next(result for result in report.results if result.name == "llm_client_chat")
    assert failed.passed is False
    assert "topsecret" not in failed.message
    assert "[REDACTED]" in failed.message
    assert all(
        result.passed for result in report.results if result.name != "llm_client_chat"
    )


def test_agent_conformance_settings_resolution_reports_provider_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import maple.llm.agent_conformance as conformance_module

    model = _full_pass_model()
    monkeypatch.setattr(
        conformance_module,
        "create_builtin_provider_registry",
        lambda: _FakeRegistry(model),
    )
    settings = LLMSettings(
        provider="fake-ok",
        model="fake-model",
        base_url="https://example.invalid/v1",
        api_key=SecretStr("fake-secret"),
    )
    report = run_agent_conformance(settings=settings)
    assert report.passed is True, report.failed_names
    assert report.model == "fake-model"
    assert report.provider == "fake-ok"


def test_agent_conformance_records_resolution_failure_and_runs_deterministic_checks() -> None:
    settings = LLMSettings(
        provider="gemini",
        model="gemini-model",
        base_url="https://example.invalid/v1",
        api_key=SecretStr("fake-secret"),
    )
    report = run_agent_conformance(settings=settings)
    assert report.passed is False
    assert report.model == "gemini-model"
    assert report.provider == "gemini"
    assert "llm_client_chat" in report.failed_names
    by_name = {result.name: result for result in report.results}
    assert "模型不可用" in by_name["llm_client_chat"].message
    for name in (
        "agent_tool_policy_narrowing",
        "agent_tool_error_redaction",
        "agent_tool_validation_failure",
        "agent_tool_timeout_retryable",
        "agent_max_iterations_limit",
        "tracing_redaction",
    ):
        assert by_name[name].passed is True, (name, by_name[name].message)


def test_agent_conformance_tracing_enabled_creates_callbacks_and_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import maple.llm.tracing as tracing_module

    fake_client = _FakeLangfuseClient()
    monkeypatch.setattr("langfuse.get_client", lambda: fake_client)
    monkeypatch.setattr(tracing_module, "is_tracing_enabled", lambda: True)
    monkeypatch.setattr(
        tracing_module, "get_langfuse_handler", lambda: object()
    )
    report = run_agent_conformance(llm=_full_pass_model())
    assert report.passed is True, report.failed_names
    assert fake_client.calls
    tracing_result = next(
        result
        for result in report.results
        if result.name == "tracing_callbacks_and_span"
    )
    assert "跳过" not in tracing_result.message
