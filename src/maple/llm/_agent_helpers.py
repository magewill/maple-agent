from __future__ import annotations

import time
from abc import ABC
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from .config import LLMSettings, load_settings
from .contracts import (
    AgentResponse,
    ApprovalRequest,
    ProviderCapabilities,
    ToolResultEvent,
    ToolStartEvent,
)
from .errors import (
    LLMConnectionError,
    LLMError,
    LLMErrorCategory,
    LLMProviderError,
    LLMTimeoutError,
)
from .factory import create_builtin_provider_registry
from .messages import content_to_text, summarize_arguments, summarize_text
from .provider import ProviderAdapter
from .registry import ProviderRegistry
from .session import SessionStore
from .tools.registry import ToolRegistry
from .tracing import trace_content_output, trace_usage_payload

def _resolve_agent_model(
    llm: BaseChatModel | None,
    settings: LLMSettings | None,
    registry: ProviderRegistry | None,
    capabilities: ProviderCapabilities | None,
) -> tuple[
    BaseChatModel,
    ProviderCapabilities | None,
    str | None,
    str | None,
    ProviderAdapter | None,
]:
    if llm is not None:
        return (
            llm,
            capabilities,
            capabilities.provider_id if capabilities is not None else None,
            None,
            None,
        )
    resolved_settings = settings or load_settings()
    active_registry = registry or create_builtin_provider_registry()
    adapter = active_registry.get_adapter(resolved_settings.provider)
    caps = adapter.capabilities
    if not caps.supported:
        from .errors import LLMUnsupportedProviderError

        available = ", ".join(active_registry.supported_ids()) or "无"
        reason = caps.reason or "未说明原因"
        raise LLMUnsupportedProviderError(
            f"模型提供方 {resolved_settings.provider} 当前不受支持: {reason}；"
            f"可用提供方: {available}",
            context={"provider_id": resolved_settings.provider},
        )
    model = active_registry.create_model(resolved_settings)
    return (
        model,
        caps,
        resolved_settings.provider,
        resolved_settings.model,
        adapter,
    )


def _classify_agent_exception(exc: Exception, adapter: ProviderAdapter | None) -> LLMError:
    if isinstance(exc, LLMError):
        return exc
    if adapter is not None:
        try:
            classified = adapter.classify_error(exc)
        except Exception:  # noqa: BLE001 适配器分类失败不得阻断错误转换
            classified = None
        if isinstance(classified, LLMError):
            return classified
    if isinstance(exc, TimeoutError):
        return LLMTimeoutError("模型调用超时")
    if isinstance(exc, ConnectionError):
        return LLMConnectionError("模型服务连接失败")
    return LLMProviderError("Agent 调用失败")


def _trace_update(observation: Any, output: dict[str, Any]) -> None:
    if observation is not None:
        _ = observation.update(output=output)


def _agent_trace_metadata(
    operation: str,
    *,
    provider: str | None,
    model: str | None,
    session_id: str | None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {"operation": operation}
    if provider is not None:
        metadata["provider"] = provider
    if model is not None:
        metadata["model"] = model
    if session_id is not None:
        metadata["session_id"] = session_id
    return metadata


def _agent_trace_output(response: AgentResponse[Any], started: float) -> dict[str, Any]:
    extra: dict[str, Any] = {
        "status": response.status,
        "tool_call_count": len(response.tool_calls),
        "duration_ms": round((time.perf_counter() - started) * 1000, 3),
        **trace_usage_payload(response.usage),
    }
    if response.pending_approvals:
        extra["pending_approval_count"] = len(response.pending_approvals)
    if response.tool_calls:
        extra["tool_names"] = sorted(
            {record.tool_name for record in response.tool_calls}
        )
    return trace_content_output(response.content, extra=extra)


def _tool_result_event_from_message(
    message: ToolMessage, excluded: frozenset[str]
) -> ToolResultEvent | None:
    if message.name and message.name in excluded:
        return None
    call_id = message.tool_call_id or "unknown"
    tool_name = message.name or "unknown"
    is_error = getattr(message, "status", None) == "error"
    error_category: LLMErrorCategory | None = None
    artifact = getattr(message, "artifact", None)
    if isinstance(artifact, dict):
        raw = cast(dict[str, object], artifact).get("error_category")
        if isinstance(raw, str):
            try:
                error_category = LLMErrorCategory(raw)
            except ValueError:
                error_category = LLMErrorCategory.TOOL
    if is_error and error_category is None:
        error_category = LLMErrorCategory.TOOL
    return ToolResultEvent(
        tool_name=tool_name,
        tool_call_id=call_id,
        status="error" if is_error else "success",
        content_summary=summarize_text(content_to_text(message.content)),
        error_category=error_category,
    )


def _tool_start_events_from_updates(
    updates: dict[str, Any],
    excluded: frozenset[str],
    approval_tools: frozenset[str],
    emitted: set[str],
) -> list[ToolStartEvent]:
    events: list[ToolStartEvent] = []
    model_update = updates.get("model")
    if not isinstance(model_update, dict):
        return events
    raw_messages = cast(dict[str, Any], model_update).get("messages")
    if not isinstance(raw_messages, list):
        return events
    for item in cast(list[object], raw_messages):
        if not isinstance(item, AIMessage):
            continue
        for call in item.tool_calls:
            name = str(call.get("name", ""))
            call_id = str(call.get("id", ""))
            if not name or not call_id:
                continue
            if name in excluded or name in approval_tools or call_id in emitted:
                continue
            emitted.add(call_id)
            events.append(
                ToolStartEvent(
                    tool_name=name,
                    tool_call_id=call_id,
                    arguments_summary=summarize_arguments(call.get("args", {})),
                )
            )
    return events


@dataclass
class _PendingRun:
    agent: Any
    config: RunnableConfig
    input_count: int
    pending_requests: list[ApprovalRequest]
    rejected_call_ids: set[str] = field(default_factory=set)
    tool_middleware: Any | None = None
    submitted_decisions: dict[str, str] | None = None


def _extract_interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    raw = result.get("__interrupt__")
    if not raw:
        return None
    items: list[object] = []
    if isinstance(raw, (list, tuple)):
        items = list(cast(Sequence[object], raw))
    else:
        items = [raw]
    for item in items:
        value = getattr(item, "value", item)
        if isinstance(value, dict):
            payload = cast(dict[str, Any], value)
            if isinstance(payload.get("action_requests"), list):
                return payload
    return None


def _pending_requests_from_interrupt(
    payload: dict[str, Any], messages: Sequence[BaseMessage]
) -> list[ApprovalRequest]:
    raw_actions = payload.get("action_requests")
    if not isinstance(raw_actions, list):
        raise LLMProviderError("工具审批中断数据无效")
    last_ai: AIMessage | None = None
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.tool_calls:
            last_ai = message
            break
    calls = list(last_ai.tool_calls) if last_ai is not None else []
    used: set[int] = set()
    requests: list[ApprovalRequest] = []
    for raw_action in cast(list[object], raw_actions):
        if not isinstance(raw_action, dict):
            continue
        action = cast(dict[str, Any], raw_action)
        req_name = str(action.get("name", ""))
        req_args = action.get("args")
        matched_index: int | None = None
        for index, call in enumerate(calls):
            if index in used:
                continue
            if call.get("name") == req_name and call.get("args") == req_args:
                matched_index = index
                break
        if matched_index is None:
            for index, call in enumerate(calls):
                if index in used:
                    continue
                if call.get("name") == req_name:
                    matched_index = index
                    break
        if matched_index is not None:
            used.add(matched_index)
            selected = calls[matched_index]
            name = str(selected.get("name") or req_name)
            call_id = str(selected.get("id") or f"call_{len(requests)}")
            args: object = selected.get("args", req_args)
        else:
            name = req_name or "unknown"
            call_id = f"call_{len(requests)}"
            args = req_args
        requests.append(
            ApprovalRequest(
                tool_name=name,
                tool_call_id=call_id,
                arguments_summary=summarize_arguments(args if args is not None else {}),
            )
        )
    if not requests:
        raise LLMProviderError("工具审批中断数据无效")
    return requests

class _AgentServiceBase(ABC):
    """AgentService mixin 共享状态与测试可注入钩子的类型声明。"""

    _system_prompt: str
    _registry: ToolRegistry
    _model: BaseChatModel
    _capabilities: ProviderCapabilities | None
    _provider: str | None
    _model_name: str | None
    _adapter: ProviderAdapter | None
    _callbacks: tuple[BaseCallbackHandler, ...]
    _max_iterations: int
    _history_max_messages: int
    _tool_timeout_seconds: float
    _response_model: type[BaseModel] | None
    _session_store: SessionStore
    _session_lock: Any
    _active_sessions: set[str]
    _pending_runs: dict[str, _PendingRun]
    _enable_tracing: bool | None

    def _trace(
        self,
        name: str,
        input: Any = None,
        *,
        metadata: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any: ...

    def _build_callbacks(
        self, callbacks: Sequence[BaseCallbackHandler] | None = None
    ) -> list[Any]: ...

    def _create_agent(self, **kwargs: Any) -> Any: ...
