from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from typing import Any, cast

from langchain.agents.structured_output import StructuredOutputError
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from .contracts import AgentResponse, ApprovalDecision, SessionState
from .errors import (
    LLMAgentLimitError,
    LLMCancelledError,
    LLMError,
    LLMSessionError,
    LLMStructuredOutputError,
    LLMValidationError,
)
from .messages import serialize_messages, trim_history
from .tracing import _tracing_scope
from ._agent_helpers import (
    _PendingRun,
    _agent_trace_metadata,
    _agent_trace_output,
    _classify_agent_exception,
    _extract_interrupt_payload,
    _pending_requests_from_interrupt,
    _trace_update,
)
from ._agent_state import _AgentStateMixin


class _AgentApprovalMixin(_AgentStateMixin):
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
        with self._trace(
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
        with self._trace(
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
