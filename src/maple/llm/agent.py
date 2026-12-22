from __future__ import annotations

import asyncio
import math
import threading
import time
import uuid
from collections.abc import AsyncIterator, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.agents.structured_output import StructuredOutputError, ToolStrategy
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from pydantic import BaseModel

from .config import (
    DEFAULT_HISTORY_MAX_MESSAGES,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_TOOL_TIMEOUT_SECONDS,
    LLMSettings,
    load_settings,
)
from .contracts import (
    AgentCompletedEvent,
    AgentResponse,
    AgentStreamEvent,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalRequiredEvent,
    ChatRequest,
    ChatResponse,
    ProviderCapabilities,
    ProviderCapability,
    SessionState,
    TextDeltaEvent,
    ToolPolicy,
    ToolResultEvent,
    ToolStartEvent,
)
from .errors import (
    LLMAgentLimitError,
    LLMApprovalRequiredError,
    LLMCancelledError,
    LLMConnectionError,
    LLMError,
    LLMErrorCategory,
    LLMProviderError,
    LLMSessionError,
    LLMStructuredOutputError,
    LLMTimeoutError,
    LLMValidationError,
)
from .factory import create_builtin_provider_registry
from .messages import (
    content_to_text,
    deserialize_messages,
    extract_finish_reason,
    extract_model_name,
    extract_tool_call_records,
    serialize_messages,
    summarize_arguments,
    summarize_text,
    sum_usage,
    to_langchain_messages,
    trim_history,
)
from .provider import ProviderAdapter, ensure_capability
from .registry import ProviderRegistry
from .session import InMemorySessionStore, SessionStore
from .tools.registry import ToolRegistry
from .tracing import (
    _guard_async_generator,
    _guard_generator,
    _tracing_scope,
    build_callbacks,
    trace,
    trace_content_output,
    trace_messages_payload,
    trace_usage_payload,
)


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


class AgentService:
    """统一的 Agent 编排、会话状态与审批恢复服务。"""

    def __init__(
        self,
        *,
        system_prompt: str,
        tools: Sequence[BaseTool] | ToolRegistry | None = None,
        llm: BaseChatModel | None = None,
        settings: LLMSettings | None = None,
        registry: ProviderRegistry | None = None,
        capabilities: ProviderCapabilities | None = None,
        callbacks: Sequence[BaseCallbackHandler] | None = None,
        max_iterations: int | None = None,
        history_max_messages: int | None = None,
        response_model: type[BaseModel] | None = None,
        session_store: SessionStore | None = None,
        tool_policy: ToolPolicy | None = None,
        tool_timeout_seconds: float | None = None,
        enable_tracing: bool | None = None,
    ) -> None:
        if not system_prompt.strip():
            raise LLMValidationError("system_prompt 不能为空")
        if max_iterations is not None and max_iterations < 1:
            raise LLMValidationError("max_iterations 必须大于等于 1")
        if history_max_messages is not None and history_max_messages < 1:
            raise LLMValidationError("history_max_messages 必须大于等于 1")
        if tool_timeout_seconds is not None and (
            not math.isfinite(tool_timeout_seconds) or tool_timeout_seconds <= 0
        ):
            raise LLMValidationError("tool_timeout_seconds 必须为正数")
        if response_model is not None:
            if not isinstance(response_model, type) or not issubclass(
                response_model, BaseModel
            ):
                raise LLMValidationError("response_model 必须是 Pydantic BaseModel 子类")
        if isinstance(tools, ToolRegistry):
            if tool_policy is not None:
                raise LLMValidationError(
                    "传入 ToolRegistry 时不能同时指定 tool_policy，请在 ToolRegistry 上配置策略"
                )
            if tool_timeout_seconds is not None:
                raise LLMValidationError(
                    "传入 ToolRegistry 时不能同时指定 tool_timeout_seconds，请在 ToolRegistry 上配置超时"
                )

        resolved_settings = settings
        if resolved_settings is None and llm is None:
            resolved_settings = load_settings()
        (
            model,
            caps,
            provider,
            model_name,
            adapter,
        ) = _resolve_agent_model(llm, resolved_settings, registry, capabilities)

        resolved_max_iterations = (
            max_iterations
            if max_iterations is not None
            else (
                resolved_settings.default_max_iterations
                if resolved_settings is not None
                else DEFAULT_MAX_ITERATIONS
            )
        )
        if resolved_max_iterations < 1:
            raise LLMValidationError("max_iterations 必须大于等于 1")

        resolved_history_limit = (
            history_max_messages
            if history_max_messages is not None
            else (
                resolved_settings.history_max_messages
                if resolved_settings is not None
                else DEFAULT_HISTORY_MAX_MESSAGES
            )
        )
        if resolved_history_limit < 1:
            raise LLMValidationError("history_max_messages 必须大于等于 1")

        resolved_tool_timeout = (
            tool_timeout_seconds
            if tool_timeout_seconds is not None
            else (
                resolved_settings.tool_timeout_seconds
                if resolved_settings is not None
                else DEFAULT_TOOL_TIMEOUT_SECONDS
            )
        )
        if not math.isfinite(resolved_tool_timeout) or resolved_tool_timeout <= 0:
            raise LLMValidationError("tool_timeout_seconds 必须为正数")

        if isinstance(tools, ToolRegistry):
            tool_registry = tools
        else:
            tool_registry = ToolRegistry(
                tools,
                default_timeout_seconds=resolved_tool_timeout,
                policy=tool_policy,
            )
        ensure_capability(caps, ProviderCapability.TIMEOUT, operation="agent")
        if tool_registry.tools:
            ensure_capability(caps, ProviderCapability.TOOL_CALLING, operation="agent")
        if response_model is not None:
            ensure_capability(
                caps, ProviderCapability.STRUCTURED_OUTPUT, operation="agent"
            )
            ensure_capability(
                caps, ProviderCapability.TOOL_CALLING, operation="agent"
            )

        self._system_prompt = system_prompt
        self._registry = tool_registry
        self._model = model
        self._capabilities = caps
        self._provider = provider
        self._model_name = model_name
        self._adapter = adapter
        self._callbacks: tuple[BaseCallbackHandler, ...] = tuple(callbacks or ())
        self._max_iterations = resolved_max_iterations
        self._history_max_messages = resolved_history_limit
        self._tool_timeout_seconds = resolved_tool_timeout
        self._response_model = response_model
        self._session_store: SessionStore = session_store or InMemorySessionStore()
        self._session_lock = threading.RLock()
        self._active_sessions: set[str] = set()
        self._pending_runs: dict[str, _PendingRun] = {}
        self._enable_tracing = enable_tracing

    def _approval_interrupt_on(self) -> dict[str, Any]:
        interrupt_on: dict[str, Any] = {}
        for tool in self._registry.tools:
            if self._registry.requires_approval(tool.name):
                interrupt_on[tool.name] = {
                    "allowed_decisions": ["approve", "reject"]
                }
        return interrupt_on

    def _compile_agent(self) -> tuple[Any, Any | None]:
        interrupt_on = self._approval_interrupt_on()
        middleware: list[Any] = []
        tool_middleware: Any | None = None
        if self._registry.tools:
            if interrupt_on:
                middleware.append(HumanInTheLoopMiddleware(interrupt_on=interrupt_on))
            tool_middleware = self._registry.create_agent_middleware()
            middleware.append(tool_middleware)
        checkpointer = InMemorySaver() if interrupt_on else None
        kwargs: dict[str, Any] = {}
        if self._response_model is not None:
            kwargs["response_format"] = ToolStrategy(
                self._response_model, handle_errors=False
            )
        if checkpointer is not None:
            kwargs["checkpointer"] = checkpointer
        agent = create_agent(
            model=self._model,
            tools=self._registry.tools,
            system_prompt=self._system_prompt,
            middleware=middleware,
            **kwargs,
        )
        return agent, tool_middleware

    def _build_config(self, thread_id: str | None = None) -> RunnableConfig:
        config: dict[str, Any] = {
            "callbacks": build_callbacks(list(self._callbacks)),
            "recursion_limit": self._max_iterations,
        }
        if thread_id is not None:
            config["configurable"] = {"thread_id": thread_id}
        return cast(RunnableConfig, config)

    def _new_thread_id(self) -> str | None:
        return uuid.uuid4().hex if self._approval_interrupt_on() else None

    @staticmethod
    def _normalize_session_id(session_id: str | None) -> str | None:
        if session_id is None:
            return None
        normalized = session_id.strip()
        if not normalized:
            raise LLMValidationError("session_id 不能为空白")
        return normalized

    def _prepare_input_messages(
        self, request: ChatRequest, session_id: str | None
    ) -> list[BaseMessage]:
        if request.system_prompt is not None:
            raise LLMValidationError(
                "AgentService 使用构造时的 system_prompt，请求中不应再提供 system_prompt"
            )
        stored_messages: list[BaseMessage] = []
        if session_id is not None:
            state = self._session_store.load(session_id)
            if state is not None:
                if state.pending_approvals:
                    raise LLMSessionError(
                        "会话存在待审批项，请先恢复或删除会话后再继续"
                    )
                stored_messages = deserialize_messages(state.messages)
        incoming = to_langchain_messages(
            ChatRequest(prompt=request.prompt, history=request.history)
        )
        if session_id is None:
            return incoming
        return trim_history(stored_messages + incoming, self._history_max_messages)

    def run(
        self, request: ChatRequest, *, session_id: str | None = None
    ) -> AgentResponse[Any]:
        """执行一次 Agent 运行；可选会话标识启用多轮状态。"""
        normalized_session = self._normalize_session_id(session_id)
        if normalized_session is not None:
            with self._session_lock:
                if normalized_session in self._active_sessions:
                    raise LLMSessionError(f"会话正在处理中: {normalized_session}")
                if normalized_session in self._pending_runs:
                    raise LLMSessionError(
                        f"会话存在待审批工具调用，请先恢复: {normalized_session}"
                    )
                self._active_sessions.add(normalized_session)
        try:
            return self._run_locked(request, normalized_session)
        finally:
            if normalized_session is not None:
                with self._session_lock:
                    self._active_sessions.discard(normalized_session)

    async def arun(
        self, request: ChatRequest, *, session_id: str | None = None
    ) -> AgentResponse[Any]:
        """异步执行一次 Agent 运行。"""
        normalized_session = self._normalize_session_id(session_id)
        if normalized_session is not None:
            with self._session_lock:
                if normalized_session in self._active_sessions:
                    raise LLMSessionError(f"会话正在处理中: {normalized_session}")
                if normalized_session in self._pending_runs:
                    raise LLMSessionError(
                        f"会话存在待审批工具调用，请先恢复: {normalized_session}"
                    )
                self._active_sessions.add(normalized_session)
        try:
            return await self._arun_locked(request, normalized_session)
        finally:
            if normalized_session is not None:
                with self._session_lock:
                    self._active_sessions.discard(normalized_session)

    def _run_locked(
        self, request: ChatRequest, session_id: str | None
    ) -> AgentResponse[Any]:
        with _tracing_scope(self._enable_tracing):
            return self._run_locked_impl(request, session_id)

    def _run_locked_impl(
        self, request: ChatRequest, session_id: str | None
    ) -> AgentResponse[Any]:
        input_messages = self._prepare_input_messages(request, session_id)
        agent, tool_middleware = self._compile_agent()
        config = self._build_config(self._new_thread_id())
        with trace(
            "agent.run",
            input=trace_messages_payload(
                input_messages,
                extra={
                    "session_id": session_id,
                    "max_iterations": self._max_iterations,
                },
            ),
            metadata=_agent_trace_metadata(
                "agent.run",
                provider=self._provider,
                model=self._model_name,
                session_id=session_id,
            ),
        ) as observation:
            started = time.perf_counter()
            try:
                raw_result = cast(
                    object, agent.invoke({"messages": input_messages}, config=config)
                )
            except GraphRecursionError as exc:
                raise LLMAgentLimitError(
                    f"Agent 达到迭代上限 {self._max_iterations}，已停止继续调用工具",
                    context={"max_iterations": str(self._max_iterations)},
                ) from exc
            except StructuredOutputError as exc:
                raise LLMStructuredOutputError(
                    "结构化输出不符合期望模式",
                    context={"operation": "agent"},
                ) from exc
            except LLMError:
                raise
            except Exception as exc:  # noqa: BLE001 边界统一映射
                raise _classify_agent_exception(exc, self._adapter) from exc
            result = self._validate_result(raw_result)
            return self._handle_run_result(
                result=result,
                input_count=len(input_messages),
                session_id=session_id,
                agent=agent,
                config=config,
                observation=observation,
                tool_middleware=tool_middleware,
                started=started,
            )

    async def _arun_locked(
        self, request: ChatRequest, session_id: str | None
    ) -> AgentResponse[Any]:
        with _tracing_scope(self._enable_tracing):
            return await self._arun_locked_impl(request, session_id)

    async def _arun_locked_impl(
        self, request: ChatRequest, session_id: str | None
    ) -> AgentResponse[Any]:
        input_messages = self._prepare_input_messages(request, session_id)
        agent, tool_middleware = await asyncio.to_thread(self._compile_agent)
        thread_id = self._new_thread_id()
        config = await asyncio.to_thread(self._build_config, thread_id)
        with trace(
            "agent.run",
            input=trace_messages_payload(
                input_messages,
                extra={
                    "session_id": session_id,
                    "max_iterations": self._max_iterations,
                },
            ),
            metadata=_agent_trace_metadata(
                "agent.run",
                provider=self._provider,
                model=self._model_name,
                session_id=session_id,
            ),
        ) as observation:
            started = time.perf_counter()
            try:
                raw_result = cast(
                    object,
                    await agent.ainvoke(
                        {"messages": input_messages}, config=config
                    ),
                )
            except asyncio.CancelledError as exc:
                _trace_update(
                    observation,
                    {
                        "status": "cancelled",
                        "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                    },
                )
                raise LLMCancelledError("Agent 调用已取消") from exc
            except GraphRecursionError as exc:
                raise LLMAgentLimitError(
                    f"Agent 达到迭代上限 {self._max_iterations}，已停止继续调用工具",
                    context={"max_iterations": str(self._max_iterations)},
                ) from exc
            except StructuredOutputError as exc:
                raise LLMStructuredOutputError(
                    "结构化输出不符合期望模式",
                    context={"operation": "agent"},
                ) from exc
            except LLMError:
                raise
            except Exception as exc:  # noqa: BLE001 边界统一映射
                raise _classify_agent_exception(exc, self._adapter) from exc
            result = self._validate_result(raw_result)
            return self._handle_run_result(
                result=result,
                input_count=len(input_messages),
                session_id=session_id,
                agent=agent,
                config=config,
                observation=observation,
                tool_middleware=tool_middleware,
                started=started,
            )

    def _handle_run_result(
        self,
        *,
        result: dict[str, Any],
        input_count: int,
        session_id: str | None,
        agent: Any,
        config: RunnableConfig,
        observation: Any,
        tool_middleware: Any | None,
        started: float,
    ) -> AgentResponse[Any]:
        messages = self._messages_from_result(result)
        new_messages = (
            messages[input_count:] if len(messages) >= input_count else messages
        )
        interrupt_payload = _extract_interrupt_payload(result)
        if interrupt_payload is not None:
            pending_requests = _pending_requests_from_interrupt(
                interrupt_payload, messages
            )
            if session_id is None:
                raise LLMApprovalRequiredError(
                    "副作用工具需要审批，请使用 session_id 重新运行以支持审批恢复"
                )
            response = self._build_response(
                result=result,
                new_messages=new_messages,
                session_id=session_id,
                rejected_call_ids=frozenset(),
                pending_approvals=pending_requests,
            )
            trimmed = trim_history(messages, self._history_max_messages)
            self._session_store.save(
                SessionState(
                    session_id=session_id,
                    messages=serialize_messages(trimmed),
                    pending_approvals=pending_requests,
                )
            )
            with self._session_lock:
                self._pending_runs[session_id] = _PendingRun(
                    agent=agent,
                    config=config,
                    input_count=input_count,
                    pending_requests=pending_requests,
                    tool_middleware=tool_middleware,
                )
            _trace_update(observation, _agent_trace_output(response, started))
            return response

        response = self._build_response(
            result=result,
            new_messages=new_messages,
            session_id=session_id,
            rejected_call_ids=frozenset(),
            pending_approvals=None,
        )
        if session_id is not None:
            trimmed = trim_history(messages, self._history_max_messages)
            self._session_store.save(
                SessionState(
                    session_id=session_id,
                    messages=serialize_messages(trimmed),
                    pending_approvals=[],
                )
            )
        _trace_update(observation, _agent_trace_output(response, started))
        return response

    def stream(
        self, request: ChatRequest, *, session_id: str | None = None
    ) -> Iterator[AgentStreamEvent]:
        """流式 Agent 运行：交付文本增量、工具事件、待审批或完成事件。"""
        ensure_capability(
            self._capabilities, ProviderCapability.STREAMING, operation="agent.stream"
        )
        normalized_session = self._normalize_session_id(session_id)
        if normalized_session is not None:
            with self._session_lock:
                if normalized_session in self._active_sessions:
                    raise LLMSessionError(f"会话正在处理中: {normalized_session}")
                if normalized_session in self._pending_runs:
                    raise LLMSessionError(
                        f"会话存在待审批工具调用，请先恢复: {normalized_session}"
                    )
                self._active_sessions.add(normalized_session)
        released = False
        try:
            for event in _guard_generator(
                self._stream_locked(request, normalized_session),
                self._enable_tracing,
            ):
                if normalized_session is not None and isinstance(
                    event, (AgentCompletedEvent, ApprovalRequiredEvent)
                ):
                    with self._session_lock:
                        self._active_sessions.discard(normalized_session)
                    released = True
                yield event
        finally:
            if normalized_session is not None and not released:
                with self._session_lock:
                    self._active_sessions.discard(normalized_session)

    async def astream(
        self, request: ChatRequest, *, session_id: str | None = None
    ) -> AsyncIterator[AgentStreamEvent]:
        """异步流式 Agent 运行。"""
        ensure_capability(
            self._capabilities, ProviderCapability.STREAMING, operation="agent.astream"
        )
        normalized_session = self._normalize_session_id(session_id)
        if normalized_session is not None:
            with self._session_lock:
                if normalized_session in self._active_sessions:
                    raise LLMSessionError(f"会话正在处理中: {normalized_session}")
                if normalized_session in self._pending_runs:
                    raise LLMSessionError(
                        f"会话存在待审批工具调用，请先恢复: {normalized_session}"
                    )
                self._active_sessions.add(normalized_session)
        released = False
        try:
            async for event in _guard_async_generator(
                self._astream_locked(request, normalized_session),
                self._enable_tracing,
            ):
                if normalized_session is not None and isinstance(
                    event, (AgentCompletedEvent, ApprovalRequiredEvent)
                ):
                    with self._session_lock:
                        self._active_sessions.discard(normalized_session)
                    released = True
                yield event
        finally:
            if normalized_session is not None and not released:
                with self._session_lock:
                    self._active_sessions.discard(normalized_session)

    def _stream_state_or_error(
        self,
        *,
        state: dict[str, Any] | None,
        interrupt_payload: dict[str, Any] | None,
        input_count: int,
        session_id: str | None,
        agent: Any,
        config: RunnableConfig,
        observation: Any,
        tool_middleware: Any | None,
        started: float,
    ) -> tuple[AgentResponse[Any], str]:
        if state is None and interrupt_payload is not None:
            try:
                snapshot = agent.get_state(config)
                values = getattr(snapshot, "values", None)
                if isinstance(values, dict):
                    state = cast(dict[str, Any], values)
            except Exception:  # noqa: BLE001 读取状态失败时使用空状态错误
                state = None
        if state is None or not isinstance(state.get("messages"), list):
            raise LLMProviderError("Agent 未返回有效的消息结果")
        state_for_result = dict(state)
        if interrupt_payload is not None:
            state_for_result["__interrupt__"] = [interrupt_payload]
        response = self._handle_run_result(
            result=state_for_result,
            input_count=input_count,
            session_id=session_id,
            agent=agent,
            config=config,
            observation=observation,
            tool_middleware=tool_middleware,
            started=started,
        )
        return response, (
            "awaiting_approval" if interrupt_payload is not None else "completed"
        )

    def _stream_locked(
        self, request: ChatRequest, session_id: str | None
    ) -> Iterator[AgentStreamEvent]:
        input_messages = self._prepare_input_messages(request, session_id)
        input_count = len(input_messages)
        agent, tool_middleware = self._compile_agent()
        config = self._build_config(self._new_thread_id())
        started = time.perf_counter()
        excluded = (
            frozenset({self._response_model.__name__})
            if self._response_model is not None
            else frozenset()
        )
        approval_tools = frozenset(self._approval_interrupt_on())
        started_tools: set[str] = set()
        emitted_results: set[str] = set()
        latest_state: dict[str, Any] | None = None
        interrupt_payload: dict[str, Any] | None = None
        with trace(
            "agent.stream",
            input=trace_messages_payload(
                input_messages,
                extra={
                    "session_id": session_id,
                    "max_iterations": self._max_iterations,
                    "streaming": True,
                },
            ),
            metadata=_agent_trace_metadata(
                "agent.stream",
                provider=self._provider,
                model=self._model_name,
                session_id=session_id,
            ),
        ) as observation:
            stream_iter: Any = None
            completed = False
            errored = False
            try:
                stream_iter = agent.stream(
                    {"messages": input_messages},
                    config=config,
                    stream_mode=["values", "updates", "messages"],
                )
                for item in stream_iter:
                    mode, chunk = cast(tuple[str, Any], item)
                    if mode == "values":
                        if isinstance(chunk, dict):
                            latest_state = cast(dict[str, Any], chunk)
                    elif mode == "updates":
                        if isinstance(chunk, dict):
                            updates = cast(dict[str, Any], chunk)
                            if "__interrupt__" in updates:
                                payload = _extract_interrupt_payload(updates)
                                if payload is not None:
                                    interrupt_payload = payload
                            for event in _tool_start_events_from_updates(
                                updates, excluded, approval_tools, started_tools
                            ):
                                yield event
                    elif mode == "messages":
                        if isinstance(chunk, tuple) and len(chunk) == 2:
                            message, metadata = cast(tuple[Any, Any], chunk)
                        else:
                            message, metadata = chunk, {}
                        node = (
                            metadata.get("langgraph_node")
                            if isinstance(metadata, dict)
                            else None
                        )
                        if isinstance(message, ToolMessage):
                            call_id = message.tool_call_id or ""
                            if call_id and call_id in emitted_results:
                                continue
                            if call_id:
                                emitted_results.add(call_id)
                            event = _tool_result_event_from_message(message, excluded)
                            if event is not None:
                                yield event
                        elif node == "model":
                            text = content_to_text(getattr(message, "content", ""))
                            if text:
                                yield TextDeltaEvent(text=text)
                completed = True
            except LLMError:
                errored = True
                raise
            except GeneratorExit:
                raise
            except GraphRecursionError as exc:
                errored = True
                raise LLMAgentLimitError(
                    f"Agent 达到迭代上限 {self._max_iterations}，已停止继续调用工具",
                    context={"max_iterations": str(self._max_iterations)},
                ) from exc
            except StructuredOutputError as exc:
                errored = True
                raise LLMStructuredOutputError(
                    "结构化输出不符合期望模式",
                    context={"operation": "agent"},
                ) from exc
            except Exception as exc:  # noqa: BLE001 边界统一映射
                errored = True
                raise _classify_agent_exception(exc, self._adapter) from exc
            finally:
                if stream_iter is not None:
                    close = getattr(stream_iter, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception:  # noqa: BLE001 资源关闭失败不覆盖主结果
                            pass
                if not completed and not errored:
                    _trace_update(observation, {"status": "cancelled"})
            response, status = self._stream_state_or_error(
                state=latest_state,
                interrupt_payload=interrupt_payload,
                input_count=input_count,
                session_id=session_id,
                agent=agent,
                config=config,
                observation=observation,
                tool_middleware=tool_middleware,
                started=started,
            )
            if status == "awaiting_approval":
                yield ApprovalRequiredEvent(
                    pending_approvals=response.pending_approvals
                )
            else:
                yield AgentCompletedEvent(response=response)

    async def _astream_locked(
        self, request: ChatRequest, session_id: str | None
    ) -> AsyncIterator[AgentStreamEvent]:
        input_messages = self._prepare_input_messages(request, session_id)
        input_count = len(input_messages)
        agent, tool_middleware = self._compile_agent()
        config = self._build_config(self._new_thread_id())
        started = time.perf_counter()
        excluded = (
            frozenset({self._response_model.__name__})
            if self._response_model is not None
            else frozenset()
        )
        approval_tools = frozenset(self._approval_interrupt_on())
        started_tools: set[str] = set()
        emitted_results: set[str] = set()
        latest_state: dict[str, Any] | None = None
        interrupt_payload: dict[str, Any] | None = None
        with trace(
            "agent.stream",
            input=trace_messages_payload(
                input_messages,
                extra={
                    "session_id": session_id,
                    "max_iterations": self._max_iterations,
                    "streaming": True,
                },
            ),
            metadata=_agent_trace_metadata(
                "agent.stream",
                provider=self._provider,
                model=self._model_name,
                session_id=session_id,
            ),
        ) as observation:
            stream_iter: Any = None
            completed = False
            errored = False
            try:
                stream_iter = agent.astream(
                    {"messages": input_messages},
                    config=config,
                    stream_mode=["values", "updates", "messages"],
                )
                async for item in stream_iter:
                    mode, chunk = cast(tuple[str, Any], item)
                    if mode == "values":
                        if isinstance(chunk, dict):
                            latest_state = cast(dict[str, Any], chunk)
                    elif mode == "updates":
                        if isinstance(chunk, dict):
                            updates = cast(dict[str, Any], chunk)
                            if "__interrupt__" in updates:
                                payload = _extract_interrupt_payload(updates)
                                if payload is not None:
                                    interrupt_payload = payload
                            for event in _tool_start_events_from_updates(
                                updates, excluded, approval_tools, started_tools
                            ):
                                yield event
                    elif mode == "messages":
                        if isinstance(chunk, tuple) and len(chunk) == 2:
                            message, metadata = cast(tuple[Any, Any], chunk)
                        else:
                            message, metadata = chunk, {}
                        node = (
                            metadata.get("langgraph_node")
                            if isinstance(metadata, dict)
                            else None
                        )
                        if isinstance(message, ToolMessage):
                            call_id = message.tool_call_id or ""
                            if call_id and call_id in emitted_results:
                                continue
                            if call_id:
                                emitted_results.add(call_id)
                            event = _tool_result_event_from_message(message, excluded)
                            if event is not None:
                                yield event
                        elif node == "model":
                            text = content_to_text(getattr(message, "content", ""))
                            if text:
                                yield TextDeltaEvent(text=text)
                completed = True
            except asyncio.CancelledError as exc:
                errored = True
                _trace_update(observation, {"status": "cancelled"})
                raise LLMCancelledError("流式 Agent 调用已取消") from exc
            except LLMError:
                errored = True
                raise
            except GeneratorExit:
                raise
            except GraphRecursionError as exc:
                errored = True
                raise LLMAgentLimitError(
                    f"Agent 达到迭代上限 {self._max_iterations}，已停止继续调用工具",
                    context={"max_iterations": str(self._max_iterations)},
                ) from exc
            except StructuredOutputError as exc:
                errored = True
                raise LLMStructuredOutputError(
                    "结构化输出不符合期望模式",
                    context={"operation": "agent"},
                ) from exc
            except Exception as exc:  # noqa: BLE001 边界统一映射
                errored = True
                raise _classify_agent_exception(exc, self._adapter) from exc
            finally:
                if stream_iter is not None:
                    aclose = getattr(stream_iter, "aclose", None)
                    if callable(aclose):
                        try:
                            await cast(Any, aclose)()
                        except (Exception, asyncio.CancelledError):
                            pass
                if not completed and not errored:
                    _trace_update(observation, {"status": "cancelled"})
            response, status = self._stream_state_or_error(
                state=latest_state,
                interrupt_payload=interrupt_payload,
                input_count=input_count,
                session_id=session_id,
                agent=agent,
                config=config,
                observation=observation,
                tool_middleware=tool_middleware,
                started=started,
            )
            if status == "awaiting_approval":
                yield ApprovalRequiredEvent(
                    pending_approvals=response.pending_approvals
                )
            else:
                yield AgentCompletedEvent(response=response)

    @staticmethod
    def _decisions_for_response(
        session_id: str,
        response: AgentResponse[Any],
        *,
        approve: bool,
        reason: str | None,
    ) -> list[ApprovalDecision]:
        if response.status != "awaiting_approval" or not response.pending_approvals:
            raise LLMValidationError(
                "响应不包含待审批项，无法生成审批决定",
                context={"session_id": session_id},
            )
        response_session = (response.session_id or "").strip()
        if response_session and response_session != session_id.strip():
            raise LLMValidationError(
                "session_id 与待审批响应不一致",
                context={"session_id": session_id},
            )
        return ApprovalDecision.for_pending(
            response.pending_approvals,
            approve=approve,
            reason=reason,
        )

    def decide(
        self,
        session_id: str,
        response: AgentResponse[Any],
        *,
        approve: bool,
        reason: str | None = None,
    ) -> AgentResponse[Any]:
        """按统一批准/拒绝决定恢复等待审批的会话。"""
        decisions = self._decisions_for_response(
            session_id, response, approve=approve, reason=reason
        )
        return self.resume(session_id, decisions)

    async def adecide(
        self,
        session_id: str,
        response: AgentResponse[Any],
        *,
        approve: bool,
        reason: str | None = None,
    ) -> AgentResponse[Any]:
        """异步按统一批准/拒绝决定恢复等待审批的会话。"""
        decisions = self._decisions_for_response(
            session_id, response, approve=approve, reason=reason
        )
        return await self.aresume(session_id, decisions)

    def resume(
        self, session_id: str, decisions: Sequence[ApprovalDecision]
    ) -> AgentResponse[Any]:
        """按调用方批准/拒绝决定恢复等待审批的会话。"""
        normalized_session = session_id.strip()
        if not normalized_session:
            raise LLMValidationError("session_id 不能为空白")
        with self._session_lock:
            if normalized_session in self._active_sessions:
                raise LLMSessionError(f"会话正在处理中: {normalized_session}")
            pending = self._pending_runs.get(normalized_session)
            if pending is None:
                raise LLMSessionError(
                    f"会话没有待审批的工具调用: {normalized_session}"
                )
            self._active_sessions.add(normalized_session)
        try:
            return self._resume_locked(pending, normalized_session, decisions)
        finally:
            with self._session_lock:
                self._active_sessions.discard(normalized_session)

    async def aresume(
        self, session_id: str, decisions: Sequence[ApprovalDecision]
    ) -> AgentResponse[Any]:
        """异步按批准/拒绝决定恢复等待审批的会话。"""
        normalized_session = session_id.strip()
        if not normalized_session:
            raise LLMValidationError("session_id 不能为空白")
        with self._session_lock:
            if normalized_session in self._active_sessions:
                raise LLMSessionError(f"会话正在处理中: {normalized_session}")
            pending = self._pending_runs.get(normalized_session)
            if pending is None:
                raise LLMSessionError(
                    f"会话没有待审批的工具调用: {normalized_session}"
                )
            self._active_sessions.add(normalized_session)
        try:
            return await self._aresume_locked(pending, normalized_session, decisions)
        finally:
            with self._session_lock:
                self._active_sessions.discard(normalized_session)

    @staticmethod
    def _prepare_approval_decisions(
        pending: _PendingRun,
        session_id: str,
        decisions: Sequence[ApprovalDecision],
    ) -> tuple[list[dict[str, Any]], set[str], set[str]]:
        decision_list = list(decisions)
        expected_ids = [item.tool_call_id for item in pending.pending_requests]
        decision_ids = [item.tool_call_id for item in decision_list]
        if (
            len(decision_ids) != len(set(decision_ids))
            or set(decision_ids) != set(expected_ids)
        ):
            raise LLMValidationError(
                "审批决定必须与当前待审批项按 tool_call_id 一一对应",
                context={"session_id": session_id},
            )
        by_id = {item.tool_call_id: item for item in decision_list}
        new_map = {
            request.tool_call_id: by_id[request.tool_call_id].decision
            for request in pending.pending_requests
        }
        if (
            pending.submitted_decisions is not None
            and new_map != pending.submitted_decisions
        ):
            raise LLMValidationError(
                "该会话已有处理中的审批决定，重试恢复时必须保持相同决定",
                context={"session_id": session_id},
            )
        hitl_decisions: list[dict[str, Any]] = []
        rejected_now: set[str] = set()
        approved_ids: set[str] = set()
        for request in pending.pending_requests:
            decision = by_id[request.tool_call_id]
            if decision.decision == "approve":
                approved_ids.add(request.tool_call_id)
                hitl_decisions.append({"type": "approve"})
            else:
                rejected_now.add(request.tool_call_id)
                payload: dict[str, Any] = {"type": "reject"}
                if decision.reason:
                    payload["message"] = decision.reason
                hitl_decisions.append(payload)
        pending.submitted_decisions = new_map
        return hitl_decisions, rejected_now, approved_ids

    def _resume_locked(
        self,
        pending: _PendingRun,
        session_id: str,
        decisions: Sequence[ApprovalDecision],
    ) -> AgentResponse[Any]:
        with _tracing_scope(self._enable_tracing):
            return self._resume_locked_impl(pending, session_id, decisions)

    def _resume_locked_impl(
        self,
        pending: _PendingRun,
        session_id: str,
        decisions: Sequence[ApprovalDecision],
    ) -> AgentResponse[Any]:
        decision_items = list(decisions)
        requested_approved = sum(
            1 for item in decision_items if item.decision == "approve"
        )
        requested_rejected = sum(
            1 for item in decision_items if item.decision == "reject"
        )
        with trace(
            "agent.resume",
            input={
                "session_id": session_id,
                "decision_count": len(decision_items),
                "approved_count": requested_approved,
                "rejected_count": requested_rejected,
            },
            metadata=_agent_trace_metadata(
                "agent.resume",
                provider=self._provider,
                model=self._model_name,
                session_id=session_id,
            ),
        ) as observation:
            started = time.perf_counter()
            hitl_decisions, rejected_now, approved_ids = (
                self._prepare_approval_decisions(pending, session_id, decision_items)
            )
            if pending.tool_middleware is not None and approved_ids:
                pending.tool_middleware.approve_calls(approved_ids)
            rejected_all = pending.rejected_call_ids | rejected_now
            try:
                raw_result = cast(
                    object,
                    pending.agent.invoke(
                        Command(resume={"decisions": hitl_decisions}),
                        config=pending.config,
                    ),
                )
            except GraphRecursionError as exc:
                raise LLMAgentLimitError(
                    f"Agent 达到迭代上限 {self._max_iterations}，已停止继续调用工具",
                    context={"max_iterations": str(self._max_iterations)},
                ) from exc
            except StructuredOutputError as exc:
                raise LLMStructuredOutputError(
                    "结构化输出不符合期望模式",
                    context={"operation": "agent"},
                ) from exc
            except LLMError:
                raise
            except Exception as exc:  # noqa: BLE001 边界统一映射
                raise _classify_agent_exception(exc, self._adapter) from exc
            result = self._validate_result(raw_result)
            return self._handle_resume_result(
                pending=pending,
                session_id=session_id,
                rejected_all=rejected_all,
                result=result,
                observation=observation,
                started=started,
            )

    async def _aresume_locked(
        self,
        pending: _PendingRun,
        session_id: str,
        decisions: Sequence[ApprovalDecision],
    ) -> AgentResponse[Any]:
        with _tracing_scope(self._enable_tracing):
            return await self._aresume_locked_impl(pending, session_id, decisions)

    async def _aresume_locked_impl(
        self,
        pending: _PendingRun,
        session_id: str,
        decisions: Sequence[ApprovalDecision],
    ) -> AgentResponse[Any]:
        decision_items = list(decisions)
        requested_approved = sum(
            1 for item in decision_items if item.decision == "approve"
        )
        requested_rejected = sum(
            1 for item in decision_items if item.decision == "reject"
        )
        with trace(
            "agent.resume",
            input={
                "session_id": session_id,
                "decision_count": len(decision_items),
                "approved_count": requested_approved,
                "rejected_count": requested_rejected,
            },
            metadata=_agent_trace_metadata(
                "agent.resume",
                provider=self._provider,
                model=self._model_name,
                session_id=session_id,
            ),
        ) as observation:
            started = time.perf_counter()
            hitl_decisions, rejected_now, approved_ids = (
                self._prepare_approval_decisions(pending, session_id, decision_items)
            )
            if pending.tool_middleware is not None and approved_ids:
                pending.tool_middleware.approve_calls(approved_ids)
            rejected_all = pending.rejected_call_ids | rejected_now
            try:
                raw_result = cast(
                    object,
                    await pending.agent.ainvoke(
                        Command(resume={"decisions": hitl_decisions}),
                        config=pending.config,
                    ),
                )
            except asyncio.CancelledError as exc:
                _trace_update(
                    observation,
                    {
                        "status": "cancelled",
                        "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                    },
                )
                raise LLMCancelledError("Agent 审批恢复已取消") from exc
            except GraphRecursionError as exc:
                raise LLMAgentLimitError(
                    f"Agent 达到迭代上限 {self._max_iterations}，已停止继续调用工具",
                    context={"max_iterations": str(self._max_iterations)},
                ) from exc
            except StructuredOutputError as exc:
                raise LLMStructuredOutputError(
                    "结构化输出不符合期望模式",
                    context={"operation": "agent"},
                ) from exc
            except LLMError:
                raise
            except Exception as exc:  # noqa: BLE001 边界统一映射
                raise _classify_agent_exception(exc, self._adapter) from exc
            result = self._validate_result(raw_result)
            return self._handle_resume_result(
                pending=pending,
                session_id=session_id,
                rejected_all=rejected_all,
                result=result,
                observation=observation,
                started=started,
            )

    def _handle_resume_result(
        self,
        *,
        pending: _PendingRun,
        session_id: str,
        rejected_all: set[str],
        result: dict[str, Any],
        observation: Any,
        started: float,
    ) -> AgentResponse[Any]:
        messages = self._messages_from_result(result)
        new_messages = (
            messages[pending.input_count :]
            if len(messages) >= pending.input_count
            else messages
        )
        interrupt_payload = _extract_interrupt_payload(result)
        if interrupt_payload is not None:
            new_requests = _pending_requests_from_interrupt(
                interrupt_payload, messages
            )
            response = self._build_response(
                result=result,
                new_messages=new_messages,
                session_id=session_id,
                rejected_call_ids=frozenset(rejected_all),
                pending_approvals=new_requests,
            )
            trimmed = trim_history(messages, self._history_max_messages)
            self._session_store.save(
                SessionState(
                    session_id=session_id,
                    messages=serialize_messages(trimmed),
                    pending_approvals=new_requests,
                )
            )
            with self._session_lock:
                self._pending_runs[session_id] = _PendingRun(
                    agent=pending.agent,
                    config=pending.config,
                    input_count=pending.input_count,
                    pending_requests=new_requests,
                    rejected_call_ids=set(rejected_all),
                    tool_middleware=pending.tool_middleware,
                )
            _trace_update(observation, _agent_trace_output(response, started))
            return response

        response = self._build_response(
            result=result,
            new_messages=new_messages,
            session_id=session_id,
            rejected_call_ids=frozenset(rejected_all),
            pending_approvals=None,
        )
        trimmed = trim_history(messages, self._history_max_messages)
        self._session_store.save(
            SessionState(
                session_id=session_id,
                messages=serialize_messages(trimmed),
                pending_approvals=[],
            )
        )
        with self._session_lock:
            self._pending_runs.pop(session_id, None)
        _trace_update(observation, _agent_trace_output(response, started))
        return response

    @staticmethod
    def _validate_result(raw_result: object) -> dict[str, Any]:
        if not isinstance(raw_result, dict):
            raise LLMProviderError("Agent 未返回有效的消息结果")
        return cast(dict[str, Any], raw_result)

    @staticmethod
    def _messages_from_result(result: dict[str, Any]) -> list[BaseMessage]:
        raw_messages = result.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise LLMProviderError("Agent 未返回有效的消息结果")
        messages: list[BaseMessage] = []
        for item in cast(list[object], raw_messages):
            if isinstance(item, BaseMessage):
                messages.append(item)
            else:
                raise LLMProviderError("Agent 未返回有效的消息结果")
        return messages

    def _build_response(
        self,
        *,
        result: dict[str, Any],
        new_messages: list[BaseMessage],
        session_id: str | None,
        rejected_call_ids: frozenset[str],
        pending_approvals: list[ApprovalRequest] | None,
    ) -> AgentResponse[Any]:
        ai_messages = [m for m in new_messages if isinstance(m, AIMessage)]
        last_ai = ai_messages[-1] if ai_messages else None
        content = content_to_text(last_ai.content) if last_ai is not None else ""
        finish_reason = extract_finish_reason(last_ai)
        usage = sum_usage(new_messages)
        ignored_names: frozenset[str] = frozenset()
        if self._response_model is not None:
            ignored_names = frozenset({self._response_model.__name__})
        tool_records = extract_tool_call_records(
            new_messages,
            rejected_call_ids=rejected_call_ids,
            exclude_tool_names=ignored_names,
        )
        structured_output: BaseModel | None = None
        status = "awaiting_approval" if pending_approvals is not None else "completed"
        if status == "completed" and self._response_model is not None:
            raw_structured = result.get("structured_response")
            if not isinstance(raw_structured, self._response_model):
                raise LLMStructuredOutputError(
                    "结构化输出不符合期望模式",
                    context={"operation": "agent"},
                )
            structured_output = raw_structured
        model_name = self._model_name or extract_model_name(last_ai)
        return AgentResponse[Any](
            content=content,
            status=status,
            session_id=session_id,
            tool_calls=tool_records,
            pending_approvals=list(pending_approvals or []),
            structured_output=structured_output,
            finish_reason=finish_reason,
            usage=usage,
            model=model_name,
            provider=self._provider,
        )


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


def chat_with_tools(
    request: ChatRequest,
    system_prompt: str,
    tools: Sequence[BaseTool] | None = None,
    llm: BaseChatModel | None = None,
    callbacks: Sequence[BaseCallbackHandler] | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    *,
    enable_tracing: bool | None = None,
) -> ChatResponse:
    """既有兼容入口：委托 AgentService 执行单次无状态 Agent 运行。"""
    service = AgentService(
        system_prompt=system_prompt,
        tools=tools,
        llm=llm,
        callbacks=callbacks,
        max_iterations=max_iterations,
        enable_tracing=enable_tracing,
    )
    with _tracing_scope(enable_tracing), trace(
        "chat_with_tools",
        input={
            "message_count": len(request.history) + 1,
            "max_iterations": max_iterations,
        },
        metadata={"operation": "chat_with_tools"},
    ):
        result = service.run(request)
    if result.status == "awaiting_approval":
        raise LLMApprovalRequiredError(
            "副作用工具需要审批，请使用 AgentService.resume 处理",
        )
    return ChatResponse(
        content=result.content,
        finish_reason=result.finish_reason,
        usage=result.usage,
        model=result.model,
        provider=result.provider,
    )
