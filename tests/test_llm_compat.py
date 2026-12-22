from __future__ import annotations

from typing import Any

import pytest
from langchain_core.tools import tool
from pydantic import BaseModel, Field

import llm
from llm import (
    AgentService,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    LLMApprovalRequiredError,
    chat,
    chat_structured,
    chat_with_tools,
)
from llm.tools.registry import declare_tool

from llm_fakes import ScriptedChatModel, StructuredScriptedModel, make_ai_message


class _LegacyPerson(BaseModel):
    name: str = Field(description="name")
    age: int = Field(ge=0, description="age")


@tool
def legacy_lookup(key: str) -> str:
    """Legacy lookup tool."""
    return f"legacy:{key}"


legacy_lookup = declare_tool(legacy_lookup, side_effect=False)


def test_public_exports_include_legacy_and_new_symbols() -> None:
    required = {
        "ChatMessage",
        "ChatRequest",
        "ChatResponse",
        "ToolResult",
        "ToolRegistry",
        "LLMSettings",
        "chat",
        "achat",
        "stream_chat",
        "astream_chat",
        "chat_structured",
        "achat_structured",
        "chat_with_tools",
        "AgentService",
        "SessionStore",
        "InMemorySessionStore",
        "ApprovalDecision",
        "ApprovalRequest",
        "ToolDeclaration",
        "ToolPolicy",
        "declare_tool",
        "ProviderRegistry",
        "ProviderAdapter",
        "run_provider_conformance",
        "LLMError",
        "LLMErrorCategory",
        "load_env",
        "load_settings",
        "get_model",
        "get_base_url",
        "get_api_key",
        "flush_tracing",
        "trace",
    }
    assert required.issubset(set(llm.__all__))
    for name in required:
        assert hasattr(llm, name), name
    assert "sk-" not in str(llm.__all__)


def test_legacy_chat_and_structured_call_styles() -> None:
    model = ScriptedChatModel(
        responses=[
            make_ai_message("legacy answer", usage=(2, 3), finish_reason="stop")
        ]
    )
    response = chat(
        ChatRequest(
            prompt="现在",
            history=[ChatMessage(role="user", content="之前")],
        ),
        llm=model,
    )
    assert isinstance(response, ChatResponse)
    assert response.content == "legacy answer"
    assert response.finish_reason == "stop"
    assert response.usage is not None and response.usage.total_tokens == 5

    expected = _LegacyPerson(name="Legacy", age=1)
    structured_model = StructuredScriptedModel(structured_response=expected)
    assert (
        chat_structured(
            ChatRequest(prompt="person"), _LegacyPerson, llm=structured_model
        )
        == expected
    )


def test_chat_with_tools_legacy_read_only_still_works() -> None:
    model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[{"name": "legacy_lookup", "args": {"key": "k"}, "id": "c1"}],
                finish_reason="tool_calls",
            ),
            make_ai_message("tools answer", finish_reason="stop"),
        ]
    )
    response = chat_with_tools(
        request=ChatRequest(prompt="look up k"),
        system_prompt="legacy sys",
        tools=[legacy_lookup],
        llm=model,
        max_iterations=5,
    )
    assert response.content == "tools answer"
    assert response.finish_reason == "stop"
    assert any(
        getattr(m, "type", "") == "system" and m.content == "legacy sys"
        for m in model.recorded_inputs[0]
    )


def test_chat_with_tools_raises_typed_error_when_approval_required() -> None:
    calls: list[str] = []

    @tool
    def legacy_mutate(key: str) -> str:
        """Mutate."""
        calls.append(key)
        return f"mutated:{key}"

    legacy_mutate = declare_tool(legacy_mutate, side_effect=True)
    model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[{"name": "legacy_mutate", "args": {"key": "k"}, "id": "c1"}],
                finish_reason="tool_calls",
            )
        ]
    )
    with pytest.raises(LLMApprovalRequiredError):
        chat_with_tools(
            ChatRequest(prompt="mutate"),
            system_prompt="sys",
            tools=[legacy_mutate],
            llm=model,
        )
    assert calls == []


def test_demo_main_approval_loop_with_fake_service(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib

    main_module = importlib.import_module("maple.main")

    events: list[str] = []

    from llm.contracts import AgentResponse, ApprovalRequest, ToolCallRecord

    def _pending_response() -> AgentResponse[Any]:
        return AgentResponse[Any](
            content="",
            status="awaiting_approval",
            session_id=main_module.DEMO_SESSION_ID,
            pending_approvals=[
                ApprovalRequest(
                    tool_name="create_after_sales_request",
                    tool_call_id="c1",
                    arguments_summary='{"order_id": "A1003"}',
                )
            ],
            tool_calls=[
                ToolCallRecord(
                    tool_name="create_after_sales_request",
                    tool_call_id="c1",
                    arguments_summary='{"order_id": "A1003"}',
                    status="pending_approval",
                )
            ],
        )

    def _completed_response() -> AgentResponse[Any]:
        return AgentResponse[Any](
            content="演示已完成",
            status="completed",
            session_id=main_module.DEMO_SESSION_ID,
        )

    class _ScriptedService:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            events.append("init")

        def run(self, request: ChatRequest, *, session_id: str | None = None) -> Any:
            events.append(f"run:{session_id}")
            return _pending_response()

        def resume(self, session_id: str, decisions: Any) -> Any:
            events.append(f"resume:{session_id}:{decisions[0].decision}")
            return _completed_response()

    monkeypatch.setattr(main_module, "AgentService", _ScriptedService)
    monkeypatch.setattr(main_module, "check_tracing_auth", lambda: False)
    monkeypatch.setattr(main_module, "flush_tracing", lambda: None)
    main_module.main()
    output = capsys.readouterr().out
    assert "待审批工具: create_after_sales_request" in output
    assert "演示已完成" in output
    assert events == ["init", f"run:{main_module.DEMO_SESSION_ID}", f"resume:{main_module.DEMO_SESSION_ID}:approve"]
    assert callable(main_module.main)
    _ = AgentService


def test_rag_public_imports_remain_available() -> None:
    from rag import MemoryRagBackend, RagService, load_rag_settings

    assert MemoryRagBackend is not None
    assert RagService is not None
    assert callable(load_rag_settings)


def test_demo_main_tolerates_tracing_auth_failure_and_flushes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib

    main_module = importlib.import_module("maple.main")
    from llm.contracts import AgentResponse
    from llm.errors import LLMTracingError

    flushed: list[bool] = []

    class _Service:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def run(
            self, request: ChatRequest, *, session_id: str | None = None
        ) -> AgentResponse[Any]:
            return AgentResponse[Any](content="降级演示完成", session_id=session_id)

    def _auth_fail() -> bool:
        raise LLMTracingError("追踪不可用")

    monkeypatch.setattr(main_module, "AgentService", _Service)
    monkeypatch.setattr(main_module, "check_tracing_auth", _auth_fail)
    monkeypatch.setattr(
        main_module, "flush_tracing", lambda: flushed.append(True)
    )
    main_module.main()
    assert "降级演示完成" in capsys.readouterr().out
    assert flushed == [True]
