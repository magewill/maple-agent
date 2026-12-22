from __future__ import annotations

import asyncio
import time
from typing import Any, cast

from langchain.agents.structured_output import StructuredOutputError
from langgraph.errors import GraphRecursionError

from .contracts import AgentResponse, ChatRequest
from .errors import (
    LLMAgentLimitError,
    LLMCancelledError,
    LLMError,
    LLMSessionError,
    LLMStructuredOutputError,
)
from .tracing import _tracing_scope, trace_messages_payload
from ._agent_helpers import (
    _agent_trace_metadata,
    _classify_agent_exception,
    _trace_update,
)
from ._agent_state import _AgentStateMixin


class _AgentExecutionMixin(_AgentStateMixin):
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
        with self._trace(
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
        with self._trace(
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
