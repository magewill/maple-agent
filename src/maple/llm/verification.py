"""通用验证检查执行框架：计时、单项异常隔离、结果收集与进度回调。

`CheckResult` 与 `VerificationReport` 是现有 `AgentConformanceCheckResult` /
`AgentConformanceReport` 的兼容别名，供业务检查与内置一致性检查复用同一套
报告模型与结构化失败诊断字段。库模块不打印、不退出进程。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from typing import cast

from . import tracing as tracing_module
from .contracts import AgentConformanceCheckResult, AgentConformanceReport
from .errors import LLMError, LLMValidationError

CheckResult = AgentConformanceCheckResult
VerificationReport = AgentConformanceReport
ProgressCallback = Callable[[AgentConformanceCheckResult], None]
CheckCallable = Callable[[], str | None]
ChecksInput = Sequence[tuple[str, CheckCallable]] | Mapping[str, CheckCallable]

_MAX_ERROR_LENGTH = 400

logger = logging.getLogger(__name__)


def safe_error_message(
    exc: Exception, *, max_length: int = _MAX_ERROR_LENGTH
) -> str:
    """构造脱敏且长度不超过 max_length 的失败详情。

    - 异常消息为空或不可字符串化时回退到异常类型名。
    - 脱敏链路自身失败时回退到异常类型名。
    - 超出长度上限时截断并追加 `...`，总长度不超过 max_length。
    """
    try:
        raw = str(exc).strip()
    except Exception:  # noqa: BLE001 异常字符串化失败不得中断验证
        raw = ""
    if not raw:
        raw = type(exc).__name__
    try:
        redacted = str(tracing_module.redact_trace_value(raw))
    except Exception:  # noqa: BLE001 脱敏失败不得影响验证结果
        logger.warning("验证失败详情脱敏失败，已回退为异常类型名")
        redacted = type(exc).__name__
    if not redacted:
        redacted = type(exc).__name__
    effective_limit = max(4, max_length)
    if len(redacted) > effective_limit:
        redacted = redacted[: effective_limit - 3] + "..."
    return redacted


def _parse_checks(
    checks: ChecksInput,
) -> list[tuple[str, CheckCallable]]:
    raw_items: list[tuple[object, object]] = []
    if isinstance(checks, Mapping):
        raw_items = list(checks.items())
    else:
        if isinstance(checks, (str, bytes)):
            raise LLMValidationError("checks 必须是检查项序列或映射，不能是字符串")
        for index, item in enumerate(checks):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise LLMValidationError(
                    f"检查项必须为 (name, callable) 二元组: index={index}"
                )
            raw_items.append((item[0], item[1]))

    validated: list[tuple[str, CheckCallable]] = []
    seen: set[str] = set()
    for raw_name, raw_check in raw_items:
        if not isinstance(raw_name, str):
            raise LLMValidationError("检查项名称必须为字符串")
        name = raw_name.strip()
        if not name:
            raise LLMValidationError("检查项名称不能为空白")
        if name in seen:
            raise LLMValidationError(f"检查项名称重复: {name}")
        if not callable(raw_check):
            raise LLMValidationError(f"检查项不是可调用对象: {name}")
        seen.add(name)
        validated.append((name, cast(CheckCallable, raw_check)))
    return validated


class CheckSuite:
    """通用验证检查执行器。

    构造时校验检查项名称与可调用性（异常统一为 `LLMValidationError`）；
    执行时逐项计时、隔离异常、收集安全失败详情并可选回调 `progress(result)`。
    进度回调自身异常只记录警告日志，不中断后续检查。
    """

    def __init__(self, checks: ChecksInput) -> None:
        self._checks: tuple[tuple[str, CheckCallable], ...] = tuple(
            _parse_checks(checks)
        )

    @property
    def names(self) -> tuple[str, ...]:
        """按执行顺序返回检查项名称（不可变）。"""
        return tuple(name for name, _ in self._checks)

    @staticmethod
    def _normalize_success_message(
        name: str, output: str | None
    ) -> str:
        if output is None:
            return "通过"
        if not isinstance(output, str):
            raise LLMValidationError(
                f"检查项 {name} 返回值必须为字符串或 None",
                context={"check": name},
            )
        return output.strip() or "通过"

    @staticmethod
    def _run_one(name: str, check: CheckCallable) -> AgentConformanceCheckResult:
        started = time.perf_counter()
        try:
            output = check()
            message = CheckSuite._normalize_success_message(name, output)
        except Exception as exc:  # noqa: BLE001 单项失败隔离到结果中
            duration_ms = round((time.perf_counter() - started) * 1000, 3)
            if isinstance(exc, LLMError):
                return AgentConformanceCheckResult(
                    name=name,
                    passed=False,
                    message=safe_error_message(exc),
                    duration_ms=duration_ms,
                    error_type=type(exc).__name__,
                    error_category=exc.category,
                    retryable=exc.retryable,
                )
            return AgentConformanceCheckResult(
                name=name,
                passed=False,
                message=safe_error_message(exc),
                duration_ms=duration_ms,
                error_type=type(exc).__name__,
            )
        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        return AgentConformanceCheckResult(
            name=name,
            passed=True,
            message=message,
            duration_ms=duration_ms,
        )

    def run(
        self, *, progress: ProgressCallback | None = None
    ) -> VerificationReport:
        """按顺序执行检查并返回报告；进度回调异常不影响检查结果。"""
        results: list[AgentConformanceCheckResult] = []
        for name, check in self._checks:
            result = self._run_one(name, check)
            results.append(result)
            if progress is not None:
                try:
                    progress(result)
                except Exception as exc:  # noqa: BLE001 进度回调失败不阻断后续检查
                    logger.warning(
                        "检查进度回调失败，已忽略: check=%s error_type=%s",
                        name,
                        type(exc).__name__,
                    )
        return VerificationReport(results=results)


def run_check_suite(
    checks: ChecksInput,
    *,
    progress: ProgressCallback | None = None,
) -> VerificationReport:
    """执行 `name -> callable` 检查列表（序列或映射）并返回统一验证报告。

    检查函数应返回 `str` 作为通过消息或返回 `None`（视为“通过”），失败时抛异常；
    单项异常被隔离并记录耗时、异常类型、LLM 错误类别与可重试标记。构造参数非法
    时抛 `LLMValidationError`；进度回调每项完成后收到 `CheckResult`。
    """
    return CheckSuite(checks).run(progress=progress)


__all__ = [
    "CheckCallable",
    "CheckResult",
    "CheckSuite",
    "ChecksInput",
    "ProgressCallback",
    "VerificationReport",
    "run_check_suite",
    "safe_error_message",
]
