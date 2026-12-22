from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any, cast

from langchain.agents.structured_output import StructuredOutputError
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError

from .contracts import (
    AgentCompletedEvent,
    AgentResponse,
    AgentStreamEvent,
    ApprovalRequiredEvent,
    ChatRequest,
    ProviderCapability,
    TextDeltaEvent,
)
from .errors import (
    LLMAgentLimitError,
    LLMCancelledError,
    LLMError,
    LLMProviderError,
    LLMSessionError,
    LLMStructuredOutputError,
)
from .messages import content_to_text
from .provider import ensure_capability
from .tracing import (
    _guard_async_generator,
    _guard_generator,
    trace_messages_payload,
)
from ._agent_helpers import (
    _agent_trace_metadata,
    _classify_agent_exception,
    _extract_interrupt_payload,
    _tool_result_event_from_message,
    _tool_start_events_from_updates,
    _trace_update,
)
from ._agent_state import _AgentStateMixin


class _AgentStreamingMixin(_AgentStateMixin):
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
        with self._trace(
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
        with self._trace(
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
