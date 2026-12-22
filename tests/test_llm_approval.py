from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.tools import tool

from maple.llm.agent import AgentService, chat_with_tools
from maple.llm.contracts import (
    AgentResponse,
    ApprovalDecision,
    ApprovalRequest,
    ChatRequest,
    ToolPolicy,
)
from maple.llm.errors import (
    LLMApprovalRequiredError,
    LLMErrorCategory,
    LLMSessionError,
    LLMValidationError,
)
from maple.llm.session import InMemorySessionStore
from maple.llm.tools.registry import ToolRegistry, declare_tool

from maple.llm.testing import ScriptedChatModel, make_ai_message


def _ai_call(name: str, args: dict[str, Any], call_id: str) -> Any:
    return make_ai_message(
        "",
        tool_calls=[{"name": name, "args": args, "id": call_id}],
        finish_reason="tool_calls",
    )


def _mutate_tool() -> tuple[Any, list[str]]:
    calls: list[str] = []

    @tool
    def mutate(key: str) -> str:
        """Mutate a key."""
        calls.append(key)
        return f"mutated:{key}"

    return declare_tool(mutate, side_effect=True), calls


def test_side_effect_interrupt_then_approve_executes_once() -> None:
    mutate, calls = _mutate_tool()
    model = ScriptedChatModel(
        responses=[
            _ai_call("mutate", {"key": "b"}, "c1"),
            make_ai_message("done after mutate"),
        ]
    )
    store = InMemorySessionStore()
    service = AgentService(
        system_prompt="sys",
        tools=[mutate],
        llm=model,
        session_store=store,
    )
    response = service.run(ChatRequest(prompt="mutate b"), session_id="s1")
    assert response.status == "awaiting_approval"
    assert response.session_id == "s1"
    assert response.pending_approvals and len(response.pending_approvals) == 1
    pending = response.pending_approvals[0]
    assert pending.tool_name == "mutate"
    assert pending.tool_call_id == "c1"
    assert pending.arguments_summary == '{"key": "b"}'
    assert pending.status == "pending"
    assert calls == []
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].status == "pending_approval"
    state = store.load("s1")
    assert state is not None and state.pending_approvals == response.pending_approvals

    with pytest.raises(LLMSessionError):
        service.run(ChatRequest(prompt="again"), session_id="s1")

    with pytest.raises(LLMValidationError):
        service.resume("s1", [ApprovalDecision(tool_call_id="wrong", decision="approve")])
    with pytest.raises(LLMValidationError):
        service.resume("s1", [])
    assert calls == []

    resumed = service.resume(
        "s1", [ApprovalDecision(tool_call_id="c1", decision="approve")]
    )
    assert resumed.status == "completed"
    assert resumed.content == "done after mutate"
    assert calls == ["b"]
    assert resumed.pending_approvals == []
    record = resumed.tool_calls[0]
    assert record.tool_call_id == "c1"
    assert record.status == "success"
    assert record.result_summary == "mutated:b"
    assert record.error_category is None
    state = store.load("s1")
    assert state is not None and state.pending_approvals == []

    with pytest.raises(LLMSessionError):
        service.resume("s1", [ApprovalDecision(tool_call_id="c1", decision="approve")])
    assert calls == ["b"]


def test_side_effect_reject_does_not_execute_and_records_rejected() -> None:
    mutate, calls = _mutate_tool()
    model = ScriptedChatModel(
        responses=[
            _ai_call("mutate", {"key": "b"}, "c1"),
            make_ai_message("done after reject"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=[mutate], llm=model)
    response = service.run(ChatRequest(prompt="mutate b"), session_id="s1")
    assert response.status == "awaiting_approval"
    resumed = service.resume(
        "s1",
        [
            ApprovalDecision(
                tool_call_id="c1", decision="reject", reason="not allowed"
            )
        ],
    )
    assert resumed.status == "completed"
    assert resumed.content == "done after reject"
    assert calls == []
    assert resumed.tool_calls[0].status == "rejected"
    assert resumed.tool_calls[0].error_category is LLMErrorCategory.APPROVAL


def test_undeclared_tool_defaults_to_side_effect_and_interrupts() -> None:
    calls: list[str] = []

    @tool
    def undeclared(key: str) -> str:
        """Undeclared tool."""
        calls.append(key)
        return f"undeclared:{key}"

    model = ScriptedChatModel(
        responses=[
            _ai_call("undeclared", {"key": "x"}, "c1"),
            make_ai_message("done"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=[undeclared], llm=model)
    response = service.run(ChatRequest(prompt="x"), session_id="s1")
    assert response.status == "awaiting_approval"
    assert response.pending_approvals[0].tool_name == "undeclared"
    assert calls == []
    resumed = service.resume(
        "s1", [ApprovalDecision(tool_call_id="c1", decision="approve")]
    )
    assert resumed.content == "done"
    assert calls == ["x"]


def test_read_only_tool_executes_without_interrupt_and_failure_isolated() -> None:
    executed: list[str] = []

    @tool
    def read_only(key: str) -> str:
        """Read only tool."""
        executed.append(key)
        return f"value:{key}"

    read_only = declare_tool(read_only, side_effect=False)

    @tool
    def broken(key: str) -> str:
        """Failing read-only tool."""
        raise RuntimeError("secret internal detail")

    broken = declare_tool(broken, side_effect=False)
    model = ScriptedChatModel(
        responses=[
            _ai_call("read_only", {"key": "a"}, "c1"),
            _ai_call("broken", {"key": "b"}, "c2"),
            make_ai_message("final answer"),
        ]
    )
    service = AgentService(
        system_prompt="sys", tools=[read_only, broken], llm=model
    )
    response = service.run(ChatRequest(prompt="go"), session_id="s1")
    assert response.status == "completed"
    assert response.content == "final answer"
    assert executed == ["a"]
    by_id = {record.tool_call_id: record for record in response.tool_calls}
    assert by_id["c1"].status == "success"
    assert by_id["c2"].status == "error"
    assert by_id["c2"].error_category is LLMErrorCategory.TOOL
    assert by_id["c2"].result_summary is not None
    assert "secret" not in by_id["c2"].result_summary


def test_multiple_side_effect_calls_mapped_by_order_and_decisions() -> None:
    mutate, calls = _mutate_tool()
    model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[
                    {"name": "mutate", "args": {"key": "a"}, "id": "c1"},
                    {"name": "mutate", "args": {"key": "b"}, "id": "c2"},
                ],
                finish_reason="tool_calls",
            ),
            make_ai_message("done both"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=[mutate], llm=model)
    response = service.run(ChatRequest(prompt="mutate both"), session_id="s1")
    assert response.status == "awaiting_approval"
    assert [r.tool_call_id for r in response.pending_approvals] == ["c1", "c2"]
    assert [r.arguments_summary for r in response.pending_approvals] == [
        '{"key": "a"}',
        '{"key": "b"}',
    ]
    resumed = service.resume(
        "s1",
        [
            ApprovalDecision(tool_call_id="c2", decision="reject", reason="no"),
            ApprovalDecision(tool_call_id="c1", decision="approve"),
        ],
    )
    assert resumed.status == "completed"
    assert resumed.content == "done both"
    assert calls == ["a"]
    by_id = {record.tool_call_id: record for record in resumed.tool_calls}
    assert by_id["c1"].status == "success"
    assert by_id["c2"].status == "rejected"


def test_new_interrupt_after_resume() -> None:
    mutate, calls = _mutate_tool()
    model = ScriptedChatModel(
        responses=[
            _ai_call("mutate", {"key": "a"}, "c1"),
            _ai_call("mutate", {"key": "b"}, "c2"),
            make_ai_message("all done"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=[mutate], llm=model)
    first = service.run(ChatRequest(prompt="two"), session_id="s1")
    assert first.status == "awaiting_approval"
    second = service.resume(
        "s1", [ApprovalDecision(tool_call_id="c1", decision="approve")]
    )
    assert second.status == "awaiting_approval"
    assert [r.tool_call_id for r in second.pending_approvals] == ["c2"]
    assert calls == ["a"]
    third = service.resume(
        "s1", [ApprovalDecision(tool_call_id="c2", decision="approve")]
    )
    assert third.status == "completed"
    assert third.content == "all done"
    assert calls == ["a", "b"]
    by_id = {record.tool_call_id: record for record in third.tool_calls}
    assert by_id["c1"].status == "success"
    assert by_id["c2"].status == "success"


def test_chat_with_tools_raises_approval_required_without_session() -> None:
    mutate, calls = _mutate_tool()
    model = ScriptedChatModel(responses=[_ai_call("mutate", {"key": "a"}, "c1")])
    with pytest.raises(LLMApprovalRequiredError):
        chat_with_tools(
            ChatRequest(prompt="mutate"),
            system_prompt="sys",
            tools=[mutate],
            llm=model,
        )
    assert calls == []


def test_resume_unknown_session_and_duplicate_decision_ids() -> None:
    mutate, calls = _mutate_tool()
    model = ScriptedChatModel(
        responses=[
            _ai_call("mutate", {"key": "a"}, "c1"),
            make_ai_message("done"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=[mutate], llm=model)
    with pytest.raises(LLMSessionError):
        service.resume("missing", [])
    response = service.run(ChatRequest(prompt="x"), session_id="s1")
    assert response.status == "awaiting_approval"
    duplicate = [
        ApprovalDecision(tool_call_id="c1", decision="approve"),
        ApprovalDecision(tool_call_id="c1", decision="reject"),
    ]
    with pytest.raises(LLMValidationError):
        service.resume("s1", duplicate)
    assert calls == []
    with pytest.raises(LLMValidationError):
        service.resume("s1", [])
    assert calls == []
    resumed = service.resume(
        "s1", [ApprovalDecision(tool_call_id="c1", decision="approve")]
    )
    assert resumed.content == "done"
    assert calls == ["a"]


def test_agent_service_tool_registry_policy_and_timeout_conflicts() -> None:
    mutate, _ = _mutate_tool()
    model = ScriptedChatModel(responses=[make_ai_message("ok")])
    registry = ToolRegistry([mutate])
    with pytest.raises(LLMValidationError):
        AgentService(
            system_prompt="sys",
            tools=registry,
            tool_policy=ToolPolicy(denied_tools=frozenset({"mutate"})),
            llm=model,
        )
    with pytest.raises(LLMValidationError):
        AgentService(
            system_prompt="sys",
            tools=registry,
            tool_timeout_seconds=1.0,
            llm=model,
        )
    service = AgentService(system_prompt="sys", tools=registry, llm=model)
    assert service.run(ChatRequest(prompt="hi")).content == "ok"


def test_agent_service_applies_policy_for_plain_tools() -> None:
    mutate, _ = _mutate_tool()
    model = ScriptedChatModel(responses=[make_ai_message("ok")])
    service = AgentService(
        system_prompt="sys",
        tools=[mutate],
        tool_policy=ToolPolicy(denied_tools=frozenset({"mutate"})),
        llm=model,
    )
    assert service._registry.tools == []  # type: ignore[attr-defined]
    assert service.run(ChatRequest(prompt="hi")).content == "ok"


def test_whitespace_tool_name_cannot_bypass_side_effect_approval() -> None:
    mutate, calls = _mutate_tool()
    model = ScriptedChatModel(
        responses=[
            _ai_call(" mutate ", {"key": "x"}, "c1"),
            make_ai_message("blocked"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=[mutate], llm=model)
    response = service.run(ChatRequest(prompt="go"), session_id="s1")
    assert calls == []
    assert response.status == "completed"
    assert response.content == "blocked"
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].status == "error"
    assert response.tool_calls[0].error_category is LLMErrorCategory.TOOL


def test_approval_resume_failure_keeps_pending_and_retry_idempotent() -> None:
    mutate, calls = _mutate_tool()
    model = ScriptedChatModel(
        responses=[
            _ai_call("mutate", {"key": "y"}, "c1"),
            make_ai_message("final after retry"),
        ],
        errors=[None, RuntimeError("model failure after tool")],
    )
    store = InMemorySessionStore()
    service = AgentService(
        system_prompt="sys", tools=[mutate], llm=model, session_store=store
    )
    awaiting = service.run(ChatRequest(prompt="go"), session_id="s1")
    assert awaiting.status == "awaiting_approval"
    with pytest.raises(Exception):
        service.resume("s1", [ApprovalDecision(tool_call_id="c1", decision="approve")])
    assert calls == ["y"]
    assert "s1" in service._pending_runs  # type: ignore[attr-defined]
    state = store.load("s1")
    assert state is not None and len(state.pending_approvals) == 1
    with pytest.raises(LLMValidationError):
        service.resume("s1", [ApprovalDecision(tool_call_id="c1", decision="reject")])
    assert calls == ["y"]
    resumed = service.resume(
        "s1", [ApprovalDecision(tool_call_id="c1", decision="approve")]
    )
    assert resumed.status == "completed"
    assert resumed.content == "final after retry"
    assert calls == ["y"]
    assert "s1" not in service._pending_runs  # type: ignore[attr-defined]
    state = store.load("s1")
    assert state is not None and state.pending_approvals == []


def test_no_session_side_effect_tool_raises_approval_required() -> None:
    mutate, calls = _mutate_tool()
    model = ScriptedChatModel(responses=[_ai_call("mutate", {"key": "a"}, "c1")])
    service = AgentService(system_prompt="sys", tools=[mutate], llm=model)
    with pytest.raises(LLMApprovalRequiredError):
        service.run(ChatRequest(prompt="x"))
    assert calls == []
    model2 = ScriptedChatModel(responses=[_ai_call("mutate", {"key": "a"}, "c2")])
    service2 = AgentService(system_prompt="sys", tools=[mutate], llm=model2)
    with pytest.raises(LLMApprovalRequiredError):
        list(service2.stream(ChatRequest(prompt="x")))
    assert calls == []


def test_stream_approval_event_releases_session_before_resume() -> None:
    mutate, calls = _mutate_tool()
    model = ScriptedChatModel(
        responses=[
            _ai_call("mutate", {"key": "b"}, "c1"),
            make_ai_message("done"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=[mutate], llm=model)
    generator: Any = service.stream(ChatRequest(prompt="x"), session_id="s1")
    try:
        events = []
        for event in generator:
            events.append(event)
            if hasattr(event, "pending_approvals"):
                break
        assert events and hasattr(events[-1], "pending_approvals")
        resumed = service.resume(
            "s1", [ApprovalDecision(tool_call_id="c1", decision="approve")]
        )
        assert resumed.content == "done"
        assert calls == ["b"]
    finally:
        generator.close()


def test_session_with_stale_pending_state_rejects_new_run() -> None:
    from maple.llm.contracts import ApprovalRequest, SessionState

    mutate, _ = _mutate_tool()
    store = InMemorySessionStore()
    store.save(
        SessionState(
            session_id="s1",
            messages=[],
            pending_approvals=[
                ApprovalRequest(
                    tool_name="mutate", tool_call_id="c1", arguments_summary="{}"
                )
            ],
        )
    )
    model = ScriptedChatModel(responses=[make_ai_message("ok")])
    service = AgentService(
        system_prompt="sys", tools=[mutate], llm=model, session_store=store
    )
    with pytest.raises(LLMSessionError):
        service.run(ChatRequest(prompt="x"), session_id="s1")


def test_agent_rejects_request_system_prompt() -> None:
    model = ScriptedChatModel(responses=[make_ai_message("ok")])
    service = AgentService(system_prompt="sys", llm=model)
    with pytest.raises(LLMValidationError):
        service.run(ChatRequest(prompt="x", system_prompt="other"))


def test_approval_decision_for_pending_builds_uniform_decisions() -> None:
    pending = [
        ApprovalRequest(
            tool_name="mutate", tool_call_id="c1", arguments_summary="{}"
        ),
        ApprovalRequest(
            tool_name="mutate", tool_call_id="c2", arguments_summary="{}"
        ),
    ]
    approved = ApprovalDecision.for_pending(pending, approve=True, reason="ignored")
    assert [(item.tool_call_id, item.decision, item.reason) for item in approved] == [
        ("c1", "approve", None),
        ("c2", "approve", None),
    ]
    rejected = ApprovalDecision.for_pending(
        pending, approve=False, reason="not allowed"
    )
    assert [(item.tool_call_id, item.decision, item.reason) for item in rejected] == [
        ("c1", "reject", "not allowed"),
        ("c2", "reject", "not allowed"),
    ]
    assert ApprovalDecision.for_pending([], approve=True) == []


def test_decide_approve_executes_side_effect_once() -> None:
    mutate, calls = _mutate_tool()
    model = ScriptedChatModel(
        responses=[
            _ai_call("mutate", {"key": "b"}, "c1"),
            make_ai_message("done after approve"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=[mutate], llm=model)
    awaiting = service.run(ChatRequest(prompt="mutate b"), session_id="s1")
    assert awaiting.status == "awaiting_approval"
    resumed = service.decide("s1", awaiting, approve=True)
    assert resumed.status == "completed"
    assert resumed.content == "done after approve"
    assert calls == ["b"]
    assert resumed.tool_calls[0].status == "success"
    assert resumed.tool_calls[0].error_category is None


def test_decide_reject_all_for_multiple_pending_items() -> None:
    mutate, calls = _mutate_tool()
    model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[
                    {"name": "mutate", "args": {"key": "a"}, "id": "c1"},
                    {"name": "mutate", "args": {"key": "b"}, "id": "c2"},
                ],
                finish_reason="tool_calls",
            ),
            make_ai_message("done after reject"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=[mutate], llm=model)
    awaiting = service.run(ChatRequest(prompt="mutate both"), session_id="s1")
    assert [item.tool_call_id for item in awaiting.pending_approvals] == ["c1", "c2"]
    resumed = service.decide(
        "s1", awaiting, approve=False, reason="bulk denied"
    )
    assert resumed.status == "completed"
    assert resumed.content == "done after reject"
    assert calls == []
    assert [record.status for record in resumed.tool_calls] == [
        "rejected",
        "rejected",
    ]
    assert all(
        record.error_category is LLMErrorCategory.APPROVAL
        for record in resumed.tool_calls
    )


def test_decide_validation_fast_failures() -> None:
    mutate, calls = _mutate_tool()
    simple_model = ScriptedChatModel(responses=[make_ai_message("ok")])
    simple_service = AgentService(system_prompt="sys", llm=simple_model)
    completed = simple_service.run(ChatRequest(prompt="hi"))
    with pytest.raises(LLMValidationError):
        simple_service.decide("s1", completed, approve=True)

    model = ScriptedChatModel(
        responses=[
            _ai_call("mutate", {"key": "a"}, "c1"),
            make_ai_message("done"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=[mutate], llm=model)
    awaiting = service.run(ChatRequest(prompt="mutate"), session_id="s1")
    with pytest.raises(LLMValidationError):
        service.decide("s2", awaiting, approve=True)
    assert calls == []

    empty = AgentResponse.model_construct(
        content="",
        status="awaiting_approval",
        session_id="s1",
        pending_approvals=[],
        tool_calls=[],
    )
    with pytest.raises(LLMValidationError):
        service.decide("s1", empty, approve=True)
    assert calls == []

    resumed = service.decide("s1", awaiting, approve=True)
    assert resumed.content == "done"
    assert calls == ["a"]


def test_adecide_async_parity_for_approve_and_reject() -> None:
    mutate, calls = _mutate_tool()

    async def _scenario() -> tuple[AgentResponse[Any], AgentResponse[Any]]:
        approve_model = ScriptedChatModel(
            responses=[
                _ai_call("mutate", {"key": "a"}, "c1"),
                make_ai_message("async approved"),
            ]
        )
        approve_service = AgentService(
            system_prompt="sys", tools=[mutate], llm=approve_model
        )
        awaiting = await approve_service.arun(
            ChatRequest(prompt="mutate a"), session_id="s1"
        )
        approved = await approve_service.adecide("s1", awaiting, approve=True)

        reject_model = ScriptedChatModel(
            responses=[
                _ai_call("mutate", {"key": "b"}, "c2"),
                make_ai_message("async rejected"),
            ]
        )
        reject_service = AgentService(
            system_prompt="sys", tools=[mutate], llm=reject_model
        )
        awaiting_reject = await reject_service.arun(
            ChatRequest(prompt="mutate b"), session_id="s2"
        )
        rejected = await reject_service.adecide(
            "s2", awaiting_reject, approve=False, reason="no"
        )
        return approved, rejected

    approved, rejected = asyncio.run(_scenario())
    assert approved.status == "completed"
    assert approved.content == "async approved"
    assert calls == ["a"]
    assert approved.tool_calls[0].status == "success"
    assert rejected.status == "completed"
    assert rejected.content == "async rejected"
    assert rejected.tool_calls[0].status == "rejected"
    assert rejected.tool_calls[0].error_category is LLMErrorCategory.APPROVAL
