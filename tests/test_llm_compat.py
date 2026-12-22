from __future__ import annotations

from typing import Any

import pytest
from langchain_core.tools import tool
from pydantic import BaseModel, Field

import maple
import maple.llm
import maple.rag
from maple.llm import AgentService, chat, chat_structured, chat_with_tools
from maple.llm.config import LLMSettings
from maple.llm.contracts import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ToolDeclaration,
    ToolPolicy,
)
from maple.llm.errors import LLMApprovalRequiredError
from maple.llm.provider import ProviderAdapter
from maple.llm.registry import ProviderRegistry
from maple.llm.session import SessionStore
from maple.llm.tools.registry import ToolRegistry, declare_tool

from maple.llm.testing import ScriptedChatModel, StructuredScriptedModel, make_ai_message


class _LegacyPerson(BaseModel):
    name: str = Field(description="name")
    age: int = Field(ge=0, description="age")


@tool
def legacy_lookup(key: str) -> str:
    """Legacy lookup tool."""
    return f"legacy:{key}"


legacy_lookup = declare_tool(legacy_lookup, side_effect=False)


def test_package_facades_are_curated() -> None:
    assert len(maple.llm.__all__) <= 20
    assert len(maple.rag.__all__) <= 20
    for name in maple.llm.__all__:
        assert hasattr(maple.llm, name), name
    for name in maple.rag.__all__:
        assert hasattr(maple.rag, name), name
    required = (
        AgentService,
        chat,
        chat_structured,
        chat_with_tools,
        LLMSettings,
        ChatMessage,
        ChatRequest,
        ChatResponse,
        ToolDeclaration,
        ToolPolicy,
        ToolRegistry,
        SessionStore,
        ProviderRegistry,
        ProviderAdapter,
    )
    assert all(item is not None for item in required)
    assert "LLMErrorCategory" not in maple.llm.__all__
    assert not hasattr(maple.llm, "LLMErrorCategory")
    assert "RagError" not in maple.rag.__all__
    assert not hasattr(maple.rag, "RagError")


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


def test_rag_public_imports_remain_available() -> None:
    from maple.rag import RagService, load_rag_settings
    from maple.rag.backends.memory import MemoryRagBackend

    assert MemoryRagBackend is not None
    assert RagService is not None
    assert callable(load_rag_settings)
