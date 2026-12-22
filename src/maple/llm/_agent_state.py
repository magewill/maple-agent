from __future__ import annotations

import asyncio
import logging
import math
import threading
import uuid
from collections.abc import Sequence
from types import TracebackType
from typing import Any, Self, cast

from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from . import tracing as _tracing_module
from .config import (
    DEFAULT_HISTORY_MAX_MESSAGES,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_TOOL_TIMEOUT_SECONDS,
    LLMSettings,
    load_settings,
)
from .contracts import (
    AgentResponse,
    ApprovalRequest,
    ChatRequest,
    ProviderCapabilities,
    ProviderCapability,
    SessionState,
    ToolPolicy,
)
from .errors import (
    LLMApprovalRequiredError,
    LLMProviderError,
    LLMSessionError,
    LLMStructuredOutputError,
    LLMValidationError,
)
from .messages import (
    content_to_text,
    deserialize_messages,
    extract_finish_reason,
    extract_model_name,
    extract_tool_call_records,
    serialize_messages,
    sum_usage,
    to_langchain_messages,
    trim_history,
)
from .provider import ensure_capability
from .registry import ProviderRegistry
from .session import InMemorySessionStore, SessionStore
from .tools.registry import ToolRegistry
from ._agent_helpers import (
    _AgentServiceBase,
    _PendingRun,
    _agent_trace_output,
    _extract_interrupt_payload,
    _pending_requests_from_interrupt,
    _resolve_agent_model,
    _trace_update,
)

logger = logging.getLogger(__name__)


class _AgentStateMixin(_AgentServiceBase):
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

    def close(self) -> None:
        """刷新全局追踪缓冲；不关闭底层模型、会话或传输资源。

        实例显式设置 `enable_tracing=False` 时跳过刷新。
        """
        if self._enable_tracing is False:
            return
        _tracing_module.flush_tracing()

    def _close_on_exit(self, exc_type: type[BaseException] | None) -> None:
        try:
            self.close()
        except Exception as exc:  # noqa: BLE001 关闭失败不得覆盖主流程异常
            if exc_type is None:
                raise
            logger.warning(
                "关闭 AgentService 刷新追踪失败，已忽略: error_type=%s",
                type(exc).__name__,
            )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        _ = (exc, tb)
        self._close_on_exit(exc_type)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        _ = (exc, tb)
        try:
            await asyncio.to_thread(self.close)
        except Exception as close_exc:  # noqa: BLE001 关闭失败不得覆盖主流程异常
            if exc_type is None:
                raise
            logger.warning(
                "关闭 AgentService 刷新追踪失败，已忽略: error_type=%s",
                type(close_exc).__name__,
            )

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
        agent = self._create_agent(
            model=self._model,
            tools=self._registry.tools,
            system_prompt=self._system_prompt,
            middleware=middleware,
            **kwargs,
        )
        return agent, tool_middleware

    def _build_config(self, thread_id: str | None = None) -> RunnableConfig:
        config: dict[str, Any] = {
            "callbacks": self._build_callbacks(list(self._callbacks)),
            "recursion_limit": self._max_iterations,
        }
        if thread_id is not None:
            config["configurable"] = {"thread_id": thread_id}
        return cast(RunnableConfig, cast(object, config))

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
