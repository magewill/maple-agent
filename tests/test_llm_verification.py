from __future__ import annotations

import logging

import pytest

from maple.llm.agent_conformance import (
    CheckResult as ExportCheckResult,
    VerificationReport as ExportVerificationReport,
    run_check_suite as export_run_check_suite,
)
from maple.llm.contracts import (
    AgentConformanceCheckResult,
    AgentConformanceReport,
)
from maple.llm.errors import LLMTimeoutError, LLMValidationError
from maple.llm.verification import (
    CheckResult,
    CheckSuite,
    VerificationReport,
    run_check_suite,
)


def test_verification_aliases_are_compatible_with_existing_contract() -> None:
    assert CheckResult is AgentConformanceCheckResult
    assert VerificationReport is AgentConformanceReport
    assert ExportCheckResult is AgentConformanceCheckResult
    assert ExportVerificationReport is AgentConformanceReport
    assert export_run_check_suite is run_check_suite
    legacy = AgentConformanceCheckResult(name="legacy", passed=True, message="ok")
    assert legacy.duration_ms is None
    assert legacy.error_type is None
    assert legacy.error_category is None
    assert legacy.retryable is None


def test_run_check_suite_sequence_and_mapping_with_progress_and_durations(
    capsys: pytest.CaptureFixture[str],
) -> None:
    progress: list[CheckResult] = []
    report = run_check_suite(
        [
            ("first", lambda: "first ok"),
            ("second", lambda: None),
        ],
        progress=progress.append,
    )
    assert report.passed is True
    assert report.passed_count == 2
    assert report.failed_count == 0
    assert report.failed_names == []
    assert [result.name for result in report.results] == ["first", "second"]
    assert [result.message for result in report.results] == ["first ok", "通过"]
    assert all(
        result.duration_ms is not None and result.duration_ms >= 0
        for result in report.results
    )
    assert [result.name for result in progress] == ["first", "second"]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""

    mapping_report = run_check_suite({"a": lambda: "A", "b": lambda: "B"})
    assert [result.name for result in mapping_report.results] == ["a", "b"]
    assert mapping_report.passed is True


def test_run_check_suite_isolates_failures_and_collects_diagnostics() -> None:
    def _llm_failure() -> str:
        raise LLMTimeoutError("timeout token=topsecret")

    def _generic_failure() -> str:
        raise RuntimeError("boom token=topsecret")

    report = run_check_suite(
        [
            ("ok_before", lambda: "ok"),
            ("llm_failure", _llm_failure),
            ("generic_failure", _generic_failure),
            ("ok_after", lambda: "still ok"),
        ]
    )
    assert report.passed is False
    assert report.failed_names == ["llm_failure", "generic_failure"]
    assert report.passed_count == 2
    assert report.failed_count == 2
    failures = report.failures()
    assert [item.name for item in failures] == ["llm_failure", "generic_failure"]

    llm_failure = failures[0]
    assert llm_failure.error_type == "LLMTimeoutError"
    assert llm_failure.error_category == "timeout"
    assert llm_failure.retryable is True
    assert "topsecret" not in llm_failure.message
    assert "[REDACTED]" in llm_failure.message
    assert llm_failure.duration_ms is not None and llm_failure.duration_ms >= 0

    generic_failure = failures[1]
    assert generic_failure.error_type == "RuntimeError"
    assert generic_failure.error_category is None
    assert generic_failure.retryable is None
    assert "topsecret" not in generic_failure.message
    assert "[REDACTED]" in generic_failure.message


def test_check_suite_progress_callback_failure_does_not_break_checks() -> None:
    seen: list[str] = []

    def _bad_progress(result: CheckResult) -> None:
        seen.append(result.name)
        raise RuntimeError("progress failed")

    report = run_check_suite(
        [("one", lambda: "ok"), ("two", lambda: "ok")],
        progress=_bad_progress,
    )
    assert report.passed is True
    assert [result.name for result in report.results] == ["one", "two"]
    assert seen == ["one", "two"]


def test_check_suite_validates_check_definitions() -> None:
    with pytest.raises(LLMValidationError):
        CheckSuite([(" ", lambda: "ok")])
    with pytest.raises(LLMValidationError):
        CheckSuite([("dup", lambda: "a"), ("dup", lambda: "b")])
    with pytest.raises(LLMValidationError):
        CheckSuite([("bad", "not-callable")])  # type: ignore[list-item]
    with pytest.raises(LLMValidationError):
        CheckSuite(["bad-shape"])  # type: ignore[list-item]
    with pytest.raises(LLMValidationError):
        CheckSuite([("a", lambda: "ok", "extra")])  # type: ignore[list-item]
    with pytest.raises(LLMValidationError):
        CheckSuite("not-a-sequence")  # type: ignore[arg-type]
    with pytest.raises(LLMValidationError):
        CheckSuite({1: lambda: "ok"})  # type: ignore[dict-item]
    suite = CheckSuite([(" a ", lambda: "A"), ("b", lambda: None)])
    assert suite.names == ("a", "b")


def test_check_suite_rejects_non_string_return_as_failed_check() -> None:
    report = run_check_suite(
        [
            ("false_result", lambda: False),  # type: ignore[list-item]
            ("object_result", lambda: object()),  # type: ignore[list-item]
            ("ok_after", lambda: "ok"),
        ]
    )
    assert report.passed is False
    assert report.failed_names == ["false_result", "object_result"]
    for result in report.failures():
        assert result.error_type == "LLMValidationError"
        assert result.error_category == "validation"
        assert result.retryable is False
    assert report.results[-1].passed is True


def test_safe_error_message_handles_empty_redaction_failure_and_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from maple.llm import tracing as tracing_module
    from maple.llm.verification import safe_error_message

    assert safe_error_message(RuntimeError()) == "RuntimeError"
    long_message = "x" * 500
    truncated = safe_error_message(RuntimeError(long_message), max_length=50)
    assert len(truncated) <= 50
    assert truncated.endswith("...")

    def _broken_redact(value: object) -> object:
        _ = value
        raise RuntimeError("redaction broken")

    monkeypatch.setattr(tracing_module, "redact_trace_value", _broken_redact)
    assert safe_error_message(RuntimeError("secret token=abc")) == "RuntimeError"


def test_check_suite_progress_failure_logs_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _bad_progress(result: CheckResult) -> None:
        _ = result
        raise RuntimeError("progress secret token=abc")

    with caplog.at_level(logging.WARNING):
        report = run_check_suite([("one", lambda: "ok")], progress=_bad_progress)
    assert report.passed is True
    assert "RuntimeError" in caplog.text
    assert "progress secret" not in caplog.text


def test_report_with_no_results_is_not_passed() -> None:
    report = VerificationReport()
    assert report.passed is False
    assert report.passed_count == 0
    assert report.failed_count == 0
    assert report.failed_names == []
    assert report.failures() == []


def test_check_result_diagnostic_invariants() -> None:
    from maple.llm.errors import LLMErrorCategory

    with pytest.raises(ValueError):
        AgentConformanceCheckResult(
            name="bad-pass",
            passed=True,
            message="ok",
            error_type="LLMTimeoutError",
        )
    with pytest.raises(ValueError):
        AgentConformanceCheckResult(
            name="bad-retryable",
            passed=False,
            message="fail",
            retryable=True,
        )
    failed = AgentConformanceCheckResult(
        name="llm-failure",
        passed=False,
        message="timeout",
        error_type="LLMTimeoutError",
        error_category=LLMErrorCategory.TIMEOUT,
        retryable=True,
    )
    assert failed.error_category is LLMErrorCategory.TIMEOUT
    assert failed.retryable is True
