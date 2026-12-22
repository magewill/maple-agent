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
from maple.llm.errors import LLMValidationError
from maple.llm.testing import StructuredScriptedModel, make_ai_message
from maple.llm.verification import CheckResult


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
        "config_and_secret_hygiene",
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
    assert len(report.results) == 21
    failed = next(result for result in report.results if result.name == "llm_client_chat")
    assert failed.passed is False
    assert "topsecret" not in failed.message
    assert "[REDACTED]" in failed.message
    assert failed.error_type == "RuntimeError"
    assert failed.duration_ms is not None and failed.duration_ms >= 0
    assert report.passed_count == 20
    assert report.failed_count == 1
    assert [item.name for item in report.failures()] == ["llm_client_chat"]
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
    failure = by_name["llm_client_chat"]
    assert failure.error_type == "LLMUnsupportedProviderError"
    assert failure.error_category == "unsupported_capability"
    assert failure.retryable is False
    assert "gemini" in failure.message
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


def test_agent_conformance_filters_include_exclude_and_groups() -> None:
    offline_report = AgentConformanceRunner(groups=["offline"]).run()
    assert offline_report.passed is True, offline_report.failed_names
    offline_names = [result.name for result in offline_report.results]
    assert len(offline_names) == 9
    assert "llm_client_chat" not in offline_names
    assert "config_and_secret_hygiene" in offline_names

    live_report = AgentConformanceRunner(
        llm=_full_pass_model(), groups=["live"]
    ).run()
    live_names = [result.name for result in live_report.results]
    assert len(live_names) == 12
    assert live_report.passed is True, live_report.failed_names
    assert set(live_names).isdisjoint(offline_names)

    include_model = StructuredScriptedModel(
        responses=[make_ai_message("OK")],
        stream_chunk_size=4,
    )
    include_report = run_agent_conformance(
        llm=include_model,
        include=["llm_client_chat", "tracing_redaction"],
    )
    assert [result.name for result in include_report.results] == [
        "llm_client_chat",
        "tracing_redaction",
    ]
    assert include_report.passed is True
    assert include_model.index == 1

    excluded_report = run_agent_conformance(
        groups=["offline"],
        exclude=["tracing_redaction", "agent_tool_policy_narrowing"],
    )
    excluded_names = [result.name for result in excluded_report.results]
    assert excluded_names == [
        "llm_client_unsupported_provider",
        "agent_tool_error_redaction",
        "agent_tool_validation_failure",
        "agent_tool_timeout_retryable",
        "agent_max_iterations_limit",
        "tracing_callbacks_and_span",
        "config_and_secret_hygiene",
    ]
    assert excluded_report.passed is True

    conflict_report = run_agent_conformance(
        include=["tracing_redaction", "llm_client_unsupported_provider"],
        exclude=["tracing_redaction"],
    )
    assert [result.name for result in conflict_report.results] == [
        "llm_client_unsupported_provider"
    ]

    for kwargs in ({"include": []}, {"groups": []}):
        empty_report = run_agent_conformance(**kwargs)  # type: ignore[arg-type]
        assert empty_report.results == []
        assert empty_report.passed is False
        assert empty_report.failed_names == []

    with pytest.raises(LLMValidationError):
        AgentConformanceRunner(include=["not_a_check"])
    with pytest.raises(LLMValidationError):
        AgentConformanceRunner(exclude=["not_a_check"])
    with pytest.raises(LLMValidationError):
        AgentConformanceRunner(include="llm_client_chat")  # type: ignore[arg-type]
    with pytest.raises(LLMValidationError):
        AgentConformanceRunner(groups=["unknown"])  # type: ignore[list-item]
    with pytest.raises(LLMValidationError):
        AgentConformanceRunner(groups="offline")  # type: ignore[arg-type]


def test_agent_conformance_progress_callbacks_and_override() -> None:
    first: list[str] = []
    runner = AgentConformanceRunner(
        llm=StructuredScriptedModel(responses=[make_ai_message("OK")]),
        include=["llm_client_chat", "tracing_redaction"],
        progress=lambda result: first.append(result.name),
    )
    report = runner.run()
    assert report.passed is True
    assert first == ["llm_client_chat", "tracing_redaction"]

    override: list[CheckResult] = []
    override_runner = AgentConformanceRunner(
        llm=StructuredScriptedModel(responses=[make_ai_message("OK")]),
        include=["llm_client_chat", "tracing_redaction"],
        progress=lambda result: first.append("constructor"),
    )
    override_runner.run(progress=override.append)
    assert [result.name for result in override] == [
        "llm_client_chat",
        "tracing_redaction",
    ]
    assert "constructor" not in first


def test_agent_conformance_reports_structured_llm_error_diagnostics() -> None:
    model = StructuredScriptedModel(
        errors=[TimeoutError("gateway token=topsecret")],
    )
    report = run_agent_conformance(llm=model, include=["llm_client_chat"])
    assert report.passed is False
    assert len(report.results) == 1
    failure = report.results[0]
    assert failure.error_type == "LLMTimeoutError"
    assert failure.error_category == "timeout"
    assert failure.retryable is True
    assert "topsecret" not in failure.message
    assert failure.duration_ms is not None and failure.duration_ms >= 0
    assert [item.name for item in report.failures()] == ["llm_client_chat"]
    assert report.passed_count == 0
    assert report.failed_count == 1


def test_agent_conformance_config_and_secret_hygiene_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_settings = LLMSettings(
        provider="openai",
        model="hygiene-model",
        base_url="https://example.invalid/v1",
        api_key=SecretStr("sk-hygiene-hidden"),
    )
    passed = run_agent_conformance(
        settings=valid_settings,
        include=["config_and_secret_hygiene"],
    )
    assert passed.passed is True, passed.failed_names
    assert "maple-agent" in passed.results[0].message
    assert "sk-hygiene-hidden" not in passed.results[0].message

    no_config = run_agent_conformance(include=["config_and_secret_hygiene"])
    assert no_config.passed is True, no_config.failed_names
    assert "跳过" in no_config.results[0].message
    assert "无任何 LLM 配置来源" in no_config.results[0].message

    monkeypatch.setenv("LLM_MODEL", "only-model-is-set")
    failed = run_agent_conformance(
        include=["config_and_secret_hygiene"],
    )
    assert failed.passed is False
    failure = failed.results[0]
    assert failure.name == "config_and_secret_hygiene"
    assert failure.error_type == "LLMConfigurationError"
    assert failure.error_category == "configuration"
    assert failure.retryable is False


def test_agent_conformance_config_hygiene_rejects_partial_dotenv_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import maple.llm.config as config_module

    def _partial_loader() -> None:
        monkeypatch.setenv("LLM_MODEL", "from-dotenv-only")

    monkeypatch.setattr(config_module, "load_env", _partial_loader)
    report = run_agent_conformance(include=["config_and_secret_hygiene"])
    assert report.passed is False
    failure = report.results[0]
    assert failure.error_type == "LLMConfigurationError"
    assert failure.error_category == "configuration"


def test_agent_conformance_config_hygiene_rejects_repr_secret_leak() -> None:
    class _LeakySettings:
        provider = "openai"
        model = "leak-model"
        base_url = "https://example.invalid/v1"
        api_key = SecretStr("sk-leak-secret")

        def __repr__(self) -> str:
            return (
                "LLMSettings(provider='openai', "
                f"api_key='{self.api_key.get_secret_value()}')"
            )

        def __str__(self) -> str:
            return repr(self)

    report = run_agent_conformance(
        settings=_LeakySettings(),  # type: ignore[arg-type]
        include=["config_and_secret_hygiene"],
    )
    assert report.passed is False
    failure = report.results[0]
    assert failure.error_type == "AssertionError"
    assert "未脱敏" in failure.message
    assert "sk-leak-secret" not in failure.message


def test_agent_conformance_config_hygiene_reports_missing_distribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.metadata

    def _missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", _missing)
    report = run_agent_conformance(include=["config_and_secret_hygiene"])
    assert report.passed is False
    failure = report.results[0]
    assert failure.error_type == "AssertionError"
    assert "未安装" in failure.message
