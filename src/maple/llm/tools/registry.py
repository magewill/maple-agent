from __future__ import annotations

import asyncio
import contextvars
import math
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, cast, override

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from ..config import DEFAULT_TOOL_TIMEOUT_SECONDS
from ..contracts import ToolDeclaration, ToolPolicy, ToolResult
from ..errors import (
    LLMCancelledError,
    LLMDuplicateToolError,
    LLMError,
    LLMErrorCategory,
    LLMToolNotFoundError,
    LLMToolPermissionError,
    LLMValidationError,
)
from ..messages import summarize_arguments, summarize_text
from ..tracing import (
    is_content_tracing_enabled,
    redact_trace_value,
    trace,
)

TOOL_DECLARATION_KEY = "maple_tool_declaration"
MAX_SYNC_TOOL_THREADS = 16


def declare_tool(
    tool: BaseTool,
    *,
    side_effect: bool = True,
    required_scopes: Sequence[str] = (),
) -> BaseTool:
    """将工具副作用与授权范围声明写入工具元数据并返回该工具。"""
    declaration = ToolDeclaration(
        side_effect=side_effect,
        required_scopes=tuple(required_scopes),
    )
    existing: dict[str, Any] = dict(tool.metadata) if tool.metadata else {}
    existing[TOOL_DECLARATION_KEY] = {
        "side_effect": declaration.side_effect,
        "required_scopes": list(declaration.required_scopes),
    }
    tool.metadata = existing
    return tool


def _tool_message_from_result(result: ToolResult, call_id: str) -> ToolMessage:
    artifact: dict[str, Any] = {
        "error_category": (
            result.error_category.value if result.error_category is not None else None
        ),
        "retryable": result.retryable if result.is_error else False,
        "duration_ms": result.duration_ms,
    }
    return ToolMessage(
        content=result.content,
        tool_call_id=call_id,
        name=result.tool_name,
        status="error" if result.is_error else "success",
        artifact=artifact,
    )


class _ToolSafetyMiddleware(AgentMiddleware):
    """Agent 工具调用中间件：精确名称校验、审批凭据与统一执行边界。"""

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry
        self._approved_call_ids: set[str] = set()
        self._lock = threading.Lock()

    def approve_calls(self, call_ids: Iterable[str]) -> None:
        """登记经审批恢复批准的调用标识（仅 AgentService 恢复流程使用）。"""
        with self._lock:
            self._approved_call_ids.update(call_ids)

    def _is_approved(self, call_id: str) -> bool:
        with self._lock:
            return bool(call_id) and call_id in self._approved_call_ids

    def _error_message(
        self, exc: LLMError, name: str, call_id: str
    ) -> ToolMessage:
        return ToolMessage(
            content=str(exc),
            tool_call_id=call_id,
            name=name or "unknown",
            status="error",
            artifact={
                "error_category": exc.category.value,
                "retryable": exc.retryable,
                "duration_ms": None,
            },
        )

    @override
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Any,
    ) -> ToolMessage:
        _ = handler
        tool_call = cast(dict[str, Any], request.tool_call)
        name = str(tool_call.get("name", ""))
        arguments = tool_call.get("args", {})
        call_id = str(tool_call.get("id", "") or "")
        try:
            result = self._registry._run_agent_call_sync(
                name,
                arguments if isinstance(arguments, dict) else {},
                tool_call_id=call_id or None,
                approved=self._is_approved(call_id),
            )
        except LLMError as exc:
            return self._error_message(exc, name, call_id)
        return _tool_message_from_result(result, call_id)

    @override
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Any,
    ) -> ToolMessage:
        _ = handler
        tool_call = cast(dict[str, Any], request.tool_call)
        name = str(tool_call.get("name", ""))
        arguments = tool_call.get("args", {})
        call_id = str(tool_call.get("id", "") or "")
        try:
            result = await self._registry._run_agent_call_async(
                name,
                arguments if isinstance(arguments, dict) else {},
                tool_call_id=call_id or None,
                approved=self._is_approved(call_id),
            )
        except LLMError as exc:
            return self._error_message(exc, name, call_id)
        return _tool_message_from_result(result, call_id)


class ToolRegistry:
    """工具注册、声明、策略与统一执行边界。"""

    def __init__(
        self,
        tools: Iterable[BaseTool] | None = None,
        *,
        default_timeout_seconds: float = DEFAULT_TOOL_TIMEOUT_SECONDS,
        policy: ToolPolicy | None = None,
    ) -> None:
        if not math.isfinite(default_timeout_seconds) or default_timeout_seconds <= 0:
            raise LLMValidationError("default_timeout_seconds 必须为正数")
        self._timeout_seconds = default_timeout_seconds
        self._policy = policy or ToolPolicy()
        self._tools: dict[str, BaseTool] = {}
        self._declarations: dict[str, ToolDeclaration] = {}
        self._sync_slots = threading.BoundedSemaphore(MAX_SYNC_TOOL_THREADS)
        for tool in tools or []:
            self.register(tool)

    def register(
        self, tool: BaseTool, *, declaration: ToolDeclaration | None = None
    ) -> None:
        name = tool.name.strip() if isinstance(tool.name, str) else ""
        if not name:
            raise LLMValidationError("工具名称不能为空白")
        if name in self._tools:
            raise LLMDuplicateToolError(f"重复注册工具: {name}")
        resolved_declaration = declaration or self._read_declaration(tool, name)
        self._tools[name] = tool
        self._declarations[name] = resolved_declaration

    @staticmethod
    def _read_declaration(tool: BaseTool, name: str) -> ToolDeclaration:
        metadata = tool.metadata if tool.metadata else {}
        raw = metadata.get(TOOL_DECLARATION_KEY)
        if raw is None:
            return ToolDeclaration()
        try:
            return ToolDeclaration.model_validate(raw)
        except ValidationError as exc:
            raise LLMValidationError(
                f"工具 {name} 的副作用声明无效",
                context={"tool_name": name},
            ) from exc

    @property
    def tools(self) -> list[BaseTool]:
        """返回策略允许提供给 Agent 的工具列表（保持注册顺序）。"""
        return [
            tool
            for name, tool in self._tools.items()
            if self._policy.is_allowed(name, self._declarations[name])
        ]

    def ids(self) -> list[str]:
        """返回所有已注册工具名称（不应用策略过滤）。"""
        return list(self._tools)

    def create_agent_middleware(self) -> Any:
        """创建供 Agent 使用的工具安全中间件（包含审批调用登记能力）。"""
        return _ToolSafetyMiddleware(self)

    def _check_registered(self, name: str) -> tuple[BaseTool, ToolDeclaration]:
        normalized = name.strip()
        if normalized not in self._tools:
            raise LLMToolNotFoundError(
                f"未知工具: {normalized}",
                context={"tool_name": normalized},
            )
        return self._tools[normalized], self._declarations[normalized]

    def get(self, name: str) -> BaseTool:
        tool, declaration = self._check_registered(name)
        self._ensure_allowed(name.strip(), declaration)
        return tool

    def get_declaration(self, name: str) -> ToolDeclaration:
        _, declaration = self._check_registered(name)
        return declaration

    def requires_approval(self, name: str) -> bool:
        """判断工具是否按潜在副作用处理并需要审批。"""
        return self.get_declaration(name).side_effect

    def _ensure_allowed(self, name: str, declaration: ToolDeclaration) -> None:
        if not self._policy.is_allowed(name, declaration):
            raise LLMToolPermissionError(
                f"工具 {name} 被策略禁止或授权范围不足",
                context={"tool_name": name},
            )

    def invoke(
        self,
        name: str,
        arguments: Mapping[str, Any] | BaseModel | None = None,
        *,
        tool_call_id: str | None = None,
        config: RunnableConfig | None = None,
    ) -> ToolResult:
        """在声明/策略/超时/脱敏/追踪边界内同步执行工具。

        公共直接调用不支持批复侧效应工具；副作用工具仅能经 AgentService
        的中断-恢复审批流程执行。
        """
        return self._run_core_sync(
            name,
            arguments,
            tool_call_id=tool_call_id,
            config=config,
            approved=False,
            exact=False,
        )

    async def ainvoke(
        self,
        name: str,
        arguments: Mapping[str, Any] | BaseModel | None = None,
        *,
        tool_call_id: str | None = None,
        config: RunnableConfig | None = None,
    ) -> ToolResult:
        """在统一边界内异步执行工具；取消以 LLMCancelledError 类型化返回。"""
        return await self._run_core_async(
            name,
            arguments,
            tool_call_id=tool_call_id,
            config=config,
            approved=False,
            exact=False,
            convert_cancel=True,
        )

    def _run_agent_call_sync(
        self,
        name: str,
        arguments: Mapping[str, Any] | BaseModel | None,
        *,
        tool_call_id: str | None,
        approved: bool,
    ) -> ToolResult:
        return self._run_core_sync(
            name,
            arguments,
            tool_call_id=tool_call_id,
            config=None,
            approved=approved,
            exact=True,
        )

    async def _run_agent_call_async(
        self,
        name: str,
        arguments: Mapping[str, Any] | BaseModel | None,
        *,
        tool_call_id: str | None,
        approved: bool,
    ) -> ToolResult:
        return await self._run_core_async(
            name,
            arguments,
            tool_call_id=tool_call_id,
            config=None,
            approved=approved,
            exact=True,
            convert_cancel=False,
        )

    def _run_core_sync(
        self,
        raw_name: str,
        arguments: Mapping[str, Any] | BaseModel | None,
        *,
        tool_call_id: str | None,
        config: RunnableConfig | None,
        approved: bool,
        exact: bool,
    ) -> ToolResult:
        normalized = raw_name if exact else raw_name.strip()
        payload = _to_payload(arguments)
        started = time.perf_counter()
        with trace(
            "tool_call",
            input=_tool_trace_input(normalized, tool_call_id, payload),
            metadata={"operation": "tool_call", "tool_name": normalized},
        ) as observation:
            try:
                tool, declaration = self._resolve_for_execution(
                    normalized, exact=exact, approved=approved
                )

                def _invoke_tool() -> object:
                    return tool.invoke(input=payload, config=config)

                result = self._execute_sync(
                    normalized,
                    _invoke_tool,
                    tool_call_id=tool_call_id,
                    started=started,
                )
            except LLMError as exc:
                _update_tool_trace_error(
                    observation, normalized, tool_call_id, exc, started
                )
                raise
            _update_tool_trace(observation, result)
        return result

    async def _run_core_async(
        self,
        raw_name: str,
        arguments: Mapping[str, Any] | BaseModel | None,
        *,
        tool_call_id: str | None,
        config: RunnableConfig | None,
        approved: bool,
        exact: bool,
        convert_cancel: bool,
    ) -> ToolResult:
        normalized = raw_name if exact else raw_name.strip()
        payload = _to_payload(arguments)
        started = time.perf_counter()
        with trace(
            "tool_call",
            input=_tool_trace_input(normalized, tool_call_id, payload),
            metadata={"operation": "tool_call", "tool_name": normalized},
        ) as observation:
            try:
                tool, declaration = self._resolve_for_execution(
                    normalized, exact=exact, approved=approved
                )

                async def _invoke_tool() -> object:
                    return await tool.ainvoke(input=payload, config=config)

                result = await self._execute_async(
                    normalized,
                    _invoke_tool,
                    tool_call_id=tool_call_id,
                    started=started,
                    convert_cancel=convert_cancel,
                )
            except asyncio.CancelledError:
                _update_tool_trace_cancelled(
                    observation, normalized, tool_call_id, started
                )
                raise
            except LLMError as exc:
                _update_tool_trace_error(
                    observation, normalized, tool_call_id, exc, started
                )
                raise
            _update_tool_trace(observation, result)
        return result

    def _resolve_for_execution(
        self, name: str, *, exact: bool, approved: bool
    ) -> tuple[BaseTool, ToolDeclaration]:
        if exact:
            if name not in self._tools:
                raise LLMToolNotFoundError(
                    f"未知工具: {name}",
                    context={"tool_name": name},
                )
            tool = self._tools[name]
            declaration = self._declarations[name]
        else:
            tool, declaration = self._check_registered(name)
        self._ensure_allowed(name, declaration)
        if declaration.side_effect and not approved:
            if exact:
                raise LLMToolPermissionError(
                    f"工具 {name} 会产生副作用，需要审批后才能执行",
                    context={"tool_name": name},
                )
            raise LLMToolPermissionError(
                f"工具 {name} 会产生副作用，请通过 AgentService 审批流程执行",
                context={"tool_name": name},
            )
        return tool, declaration

    def _execute_sync(
        self,
        tool_name: str,
        call: Callable[[], object],
        *,
        tool_call_id: str | None,
        started: float,
    ) -> ToolResult:
        if not self._sync_slots.acquire(blocking=False):
            return self._error_result(
                tool_name,
                LLMErrorCategory.TOOL,
                f"工具 {tool_name} 并发执行达到上限",
                tool_call_id=tool_call_id,
                started=started,
            )
        outcome: dict[str, object] = {}
        done = threading.Event()
        context = contextvars.copy_context()

        def _target() -> None:
            try:
                outcome["value"] = context.run(call)
            except BaseException as exc:  # noqa: BLE001 工作线程捕获后交回主线程处理
                outcome["error"] = exc
            finally:
                done.set()
                self._sync_slots.release()

        thread = threading.Thread(
            target=_target,
            name=f"maple-tool-{tool_name}",
            daemon=True,
        )
        thread.start()
        if not done.wait(self._timeout_seconds):
            return self._error_result(
                tool_name,
                LLMErrorCategory.TIMEOUT,
                f"工具 {tool_name} 执行超时",
                tool_call_id=tool_call_id,
                started=started,
                retryable=True,
            )
        error = outcome.get("error")
        if error is not None:
            return self._error_from_exception(
                tool_name, error, tool_call_id=tool_call_id, started=started
            )
        return ToolResult(
            tool_name=tool_name,
            content=_to_content(outcome.get("value")),
            is_error=False,
            tool_call_id=tool_call_id,
            duration_ms=_elapsed_ms(started),
        )

    async def _execute_async(
        self,
        tool_name: str,
        call: Callable[[], Any],
        *,
        tool_call_id: str | None,
        started: float,
        convert_cancel: bool,
    ) -> ToolResult:
        try:
            raw = await asyncio.wait_for(call(), timeout=self._timeout_seconds)
        except asyncio.CancelledError as exc:
            if convert_cancel:
                raise LLMCancelledError(
                    f"工具 {tool_name} 执行已取消",
                    context={"tool_name": tool_name},
                ) from exc
            raise
        except TimeoutError:
            return self._error_result(
                tool_name,
                LLMErrorCategory.TIMEOUT,
                f"工具 {tool_name} 执行超时",
                tool_call_id=tool_call_id,
                started=started,
                retryable=True,
            )
        except ValidationError:
            return self._error_result(
                tool_name,
                LLMErrorCategory.VALIDATION,
                f"工具 {tool_name} 参数校验失败",
                tool_call_id=tool_call_id,
                started=started,
            )
        except LLMError as exc:
            return self._error_result(
                tool_name,
                exc.category,
                f"工具 {tool_name} 执行失败（{exc.category.value}）",
                tool_call_id=tool_call_id,
                started=started,
                retryable=exc.retryable,
            )
        except Exception:  # noqa: BLE001 工具异常统一脱敏为结构化结果
            return self._error_result(
                tool_name,
                LLMErrorCategory.TOOL,
                f"工具 {tool_name} 执行失败",
                tool_call_id=tool_call_id,
                started=started,
            )
        return ToolResult(
            tool_name=tool_name,
            content=_to_content(raw),
            is_error=False,
            tool_call_id=tool_call_id,
            duration_ms=_elapsed_ms(started),
        )

    def _error_from_exception(
        self,
        tool_name: str,
        error: object,
        *,
        tool_call_id: str | None,
        started: float,
    ) -> ToolResult:
        if isinstance(error, ValidationError):
            return self._error_result(
                tool_name,
                LLMErrorCategory.VALIDATION,
                f"工具 {tool_name} 参数校验失败",
                tool_call_id=tool_call_id,
                started=started,
            )
        if isinstance(error, LLMError):
            return self._error_result(
                tool_name,
                error.category,
                f"工具 {tool_name} 执行失败（{error.category.value}）",
                tool_call_id=tool_call_id,
                started=started,
                retryable=error.retryable,
            )
        if isinstance(error, TimeoutError):
            return self._error_result(
                tool_name,
                LLMErrorCategory.TIMEOUT,
                f"工具 {tool_name} 执行超时",
                tool_call_id=tool_call_id,
                started=started,
                retryable=True,
            )
        if isinstance(error, Exception):
            return self._error_result(
                tool_name,
                LLMErrorCategory.TOOL,
                f"工具 {tool_name} 执行失败",
                tool_call_id=tool_call_id,
                started=started,
            )
        if isinstance(error, BaseException):
            raise error
        return self._error_result(
            tool_name,
            LLMErrorCategory.TOOL,
            f"工具 {tool_name} 执行失败",
            tool_call_id=tool_call_id,
            started=started,
        )

    @staticmethod
    def _error_result(
        tool_name: str,
        category: LLMErrorCategory,
        content: str,
        *,
        tool_call_id: str | None,
        started: float,
        retryable: bool = False,
    ) -> ToolResult:
        return ToolResult(
            tool_name=tool_name,
            content=content,
            is_error=True,
            tool_call_id=tool_call_id,
            error_category=category,
            retryable=retryable,
            duration_ms=_elapsed_ms(started),
        )


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)


def _to_payload(arguments: Mapping[str, Any] | BaseModel | None) -> dict[str, Any]:
    if isinstance(arguments, BaseModel):
        return arguments.model_dump()
    if arguments is None:
        return {}
    return dict(arguments)


def _to_content(value: object) -> str:
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    if isinstance(value, str):
        return value
    return str(value)


def _tool_trace_input(
    tool_name: str, tool_call_id: str | None, payload: Mapping[str, Any]
) -> dict[str, Any]:
    data: dict[str, Any] = {"tool_name": tool_name, "tool_call_id": tool_call_id}
    if is_content_tracing_enabled():
        data["arguments_summary"] = redact_trace_value(
            summarize_arguments(payload)
        )
    return data


def _update_tool_trace(observation: Any, result: ToolResult) -> None:
    if observation is None:
        return
    output: dict[str, Any] = {
        "tool_name": result.tool_name,
        "tool_call_id": result.tool_call_id,
        "status": "error" if result.is_error else "success",
        "error_category": (
            result.error_category.value
            if result.error_category is not None
            else None
        ),
        "duration_ms": result.duration_ms,
    }
    if result.is_error:
        output["retryable"] = result.retryable
    if is_content_tracing_enabled():
        output["result_summary"] = summarize_text(
            str(redact_trace_value(result.content))
        )
    _ = observation.update(output=output)


def _update_tool_trace_error(
    observation: Any,
    tool_name: str,
    tool_call_id: str | None,
    exc: LLMError,
    started: float,
) -> None:
    if observation is None:
        return
    output: dict[str, Any] = {
        "tool_name": tool_name,
        "tool_call_id": tool_call_id,
        "status": (
            "cancelled"
            if exc.category is LLMErrorCategory.CANCELLED
            else "error"
        ),
        "error_category": exc.category.value,
        "retryable": exc.retryable,
        "duration_ms": _elapsed_ms(started),
    }
    _ = observation.update(output=output)


def _update_tool_trace_cancelled(
    observation: Any,
    tool_name: str,
    tool_call_id: str | None,
    started: float,
) -> None:
    if observation is None:
        return
    _ = observation.update(
        output={
            "tool_name": tool_name,
            "tool_call_id": tool_call_id,
            "status": "cancelled",
            "error_category": LLMErrorCategory.CANCELLED.value,
            "retryable": False,
            "duration_ms": _elapsed_ms(started),
        }
    )
