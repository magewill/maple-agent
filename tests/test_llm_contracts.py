from __future__ import annotations

import pytest
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from maple.llm.contracts import (
    AgentCompletedEvent,
    AgentResponse,
    AgentStreamEvent,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalRequiredEvent,
    ChatCompletedEvent,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ChatStreamEvent,
    ProviderCapabilities,
    ProviderCapability,
    ProviderConformanceCheckResult,
    ProviderConformanceReport,
    SessionState,
    TextDeltaEvent,
    TokenUsage,
    ToolCallRecord,
    ToolDeclaration,
    ToolPolicy,
    ToolResult,
    ToolResultEvent,
    ToolStartEvent,
)
from maple.llm.errors import (
    LLMAgentLimitError,
    LLMApprovalRequiredError,
    LLMAuthenticationError,
    LLMCancelledError,
    LLMConfigurationError,
    LLMConnectionError,
    LLMContentPolicyError,
    LLMDuplicateToolError,
    LLMError,
    LLMErrorCategory,
    LLMMissingDependencyError,
    LLMProviderError,
    LLMRateLimitError,
    LLMServerError,
    LLMSessionError,
    LLMStructuredOutputError,
    LLMTimeoutError,
    LLMToolError,
    LLMToolNotFoundError,
    LLMToolPermissionError,
    LLMTracingError,
    LLMUnsupportedCapabilityError,
    LLMUnsupportedProviderError,
    LLMValidationError,
)


class _Person(BaseModel):
    name: str = Field(description="name")
    age: int = Field(description="age")


def test_chat_message_and_request_defaults_and_validation() -> None:
    request = ChatRequest(prompt="你好")
    assert request.history == []
    assert request.system_prompt is None
    with pytest.raises(ValidationError):
        ChatRequest(prompt="")
    with pytest.raises(ValidationError):
        ChatRequest(prompt="你好", system_prompt="   ")
    with pytest.raises(ValidationError):
        ChatMessage(role="tool", content="x")  # type: ignore[arg-type]


def test_chat_response_backwards_compatible_defaults() -> None:
    response = ChatResponse(content="hi")
    assert response.content == "hi"
    assert response.finish_reason is None
    assert response.usage is None
    assert response.model is None
    assert response.provider is None
    with pytest.raises(ValidationError):
        response.content = "changed"  # type: ignore[misc]


def test_token_usage_validation() -> None:
    usage = TokenUsage(input_tokens=3, output_tokens=4, total_tokens=7)
    assert usage.total_tokens == 7
    partial = TokenUsage(input_tokens=3)
    assert partial.output_tokens is None and partial.total_tokens is None
    with pytest.raises(ValidationError):
        TokenUsage(input_tokens=-1)


def test_provider_capabilities_invariants() -> None:
    openai = ProviderCapabilities(
        provider_id=" OpenAI ",
        supports_tool_calling=True,
        supports_structured_output=True,
        supports_streaming=True,
        supports_timeout=True,
    )
    assert openai.provider_id == "openai"
    assert openai.supported is True
    assert openai.supports_capability(ProviderCapability.TOOL_CALLING)
    assert set(openai.supported_capability_names()) == {
        "tool_calling",
        "structured_output",
        "streaming",
        "timeout",
    }

    with pytest.raises(ValidationError):
        ProviderCapabilities(provider_id="gemini", supported=False)
    with pytest.raises(ValidationError):
        ProviderCapabilities(
            provider_id="gemini",
            supported=False,
            supports_streaming=True,
            reason="empty shell",
        )
    gemini = ProviderCapabilities(
        provider_id="gemini",
        supported=False,
        reason="empty shell",
        alternative="use openai",
    )
    assert gemini.supports_capability(ProviderCapability.TOOL_CALLING) is False
    assert gemini.supported_capability_names() == []
    with pytest.raises(ValidationError):
        ProviderCapabilities(provider_id="  ")


def test_tool_declaration_and_policy() -> None:
    default = ToolDeclaration()
    assert default.side_effect is True
    assert default.required_scopes == ()
    declared = ToolDeclaration(
        side_effect=False, required_scopes=(" orders:read ", "orders:read", "profile")
    )
    assert declared.required_scopes == ("orders:read", "profile")
    with pytest.raises(ValidationError):
        ToolDeclaration(required_scopes=("  ",))

    policy = ToolPolicy(
        allowed_tools=frozenset({"lookup", "mutate"}),
        denied_tools=frozenset({"mutate"}),
        granted_scopes=frozenset({"orders:read"}),
    )
    assert policy.is_allowed("lookup", ToolDeclaration(side_effect=False)) is True
    assert policy.is_allowed("mutate", ToolDeclaration(side_effect=False)) is False
    assert policy.is_allowed("other", ToolDeclaration()) is False
    assert policy.is_allowed("lookup", declared) is False
    scoped = ToolDeclaration(required_scopes=("orders:read",))
    assert policy.is_allowed("lookup", scoped) is True
    assert ToolPolicy().is_allowed("anything", ToolDeclaration()) is True
    with pytest.raises(ValidationError):
        ToolPolicy(denied_tools=frozenset({""}))


def test_tool_result_and_record_invariants() -> None:
    legacy = ToolResult(tool_name="t", content="ok", is_error=False)
    assert legacy.tool_call_id is None
    assert legacy.error_category is None
    error = ToolResult(
        tool_name="t",
        content="failed",
        is_error=True,
        tool_call_id="c1",
        error_category=LLMErrorCategory.TOOL,
        duration_ms=1.5,
    )
    assert error.error_category is LLMErrorCategory.TOOL
    with pytest.raises(ValidationError):
        ToolResult(tool_name="t", content="failed", is_error=True)
    with pytest.raises(ValidationError):
        ToolResult(tool_name="t", content="ok", retryable=True)
    with pytest.raises(ValidationError):
        ToolResult(tool_name="t", content="ok", duration_ms=-1)

    record = ToolCallRecord(
        tool_name="t",
        tool_call_id="c1",
        arguments_summary="{}",
        status="pending_approval",
    )
    assert record.error_category is None
    with pytest.raises(ValidationError):
        ToolCallRecord(
            tool_name="t",
            tool_call_id="c1",
            arguments_summary="{}",
            status="error",
        )
    for status in ("error", "rejected"):
        rejected = ToolCallRecord(
            tool_name="t",
            tool_call_id="c1",
            arguments_summary="{}",
            status=status,  # type: ignore[arg-type]
            error_category=LLMErrorCategory.TOOL,
        )
        assert rejected.error_category is LLMErrorCategory.TOOL
    with pytest.raises(ValidationError):
        ToolCallRecord(
            tool_name="t",
            tool_call_id="c1",
            arguments_summary="{}",
            status="unknown",  # type: ignore[arg-type]
        )


def test_approval_models() -> None:
    request = ApprovalRequest(
        tool_name="mutate", tool_call_id="c1", arguments_summary="{...}"
    )
    assert request.status == "pending"
    approve = ApprovalDecision(tool_call_id="c1", decision="approve")
    reject = ApprovalDecision(
        tool_call_id="c1", decision="reject", reason="not allowed"
    )
    assert approve.reason is None
    assert reject.decision == "reject"
    with pytest.raises(ValidationError):
        ApprovalDecision(tool_call_id="c1", decision="edit")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ApprovalDecision(tool_call_id="", decision="approve")


def test_agent_response_and_session_state() -> None:
    base = AgentResponse(content="hi")
    assert base.status == "completed"
    assert base.tool_calls == []
    assert base.pending_approvals == []

    structured = AgentResponse[_Person](
        content="",
        structured_output=_Person(name="A", age=1),
    )
    assert structured.structured_output == _Person(name="A", age=1)

    pending = AgentResponse(
        status="awaiting_approval",
        pending_approvals=[
            ApprovalRequest(tool_name="mutate", tool_call_id="c1", arguments_summary="{}")
        ],
        tool_calls=[
            ToolCallRecord(
                tool_name="mutate",
                tool_call_id="c1",
                arguments_summary="{}",
                status="pending_approval",
            )
        ],
    )
    assert pending.status == "awaiting_approval"
    with pytest.raises(ValidationError):
        AgentResponse(status="awaiting_approval")
    with pytest.raises(ValidationError):
        AgentResponse(
            status="awaiting_approval",
            pending_approvals=[
                ApprovalRequest(tool_name="mutate", tool_call_id="c1", arguments_summary="{}")
            ],
        )
    with pytest.raises(ValidationError):
        AgentResponse(
            content="x",
            pending_approvals=[
                ApprovalRequest(tool_name="mutate", tool_call_id="c1", arguments_summary="{}")
            ],
        )

    state = SessionState(session_id="s1")
    assert state.messages == [] and state.pending_approvals == []
    with pytest.raises(ValidationError):
        SessionState(session_id="")


def test_stream_event_models_and_unions() -> None:
    delta = TextDeltaEvent(text="he")
    assert delta.type == "text_delta"
    with pytest.raises(ValidationError):
        TextDeltaEvent(text="")
    start = ToolStartEvent(tool_name="t", tool_call_id="c1", arguments_summary="{}")
    assert start.type == "tool_start"
    result = ToolResultEvent(
        tool_name="t",
        tool_call_id="c1",
        status="success",
        content_summary="ok",
    )
    assert result.error_category is None
    with pytest.raises(ValidationError):
        ToolResultEvent(
            tool_name="t", tool_call_id="c1", status="error", content_summary="bad"
        )
    error_result = ToolResultEvent(
        tool_name="t",
        tool_call_id="c1",
        status="error",
        content_summary="bad",
        error_category=LLMErrorCategory.TIMEOUT,
    )
    assert error_result.error_category is LLMErrorCategory.TIMEOUT
    approval = ApprovalRequiredEvent(
        pending_approvals=[
            ApprovalRequest(tool_name="t", tool_call_id="c1", arguments_summary="{}")
        ]
    )
    assert approval.type == "approval_required"
    with pytest.raises(ValidationError):
        ApprovalRequiredEvent(pending_approvals=[])
    chat_done = ChatCompletedEvent(response=ChatResponse(content="done"))
    assert chat_done.type == "chat_completed"
    agent_done = AgentCompletedEvent(response=AgentResponse(content="done"))
    assert agent_done.type == "agent_completed"

    chat_adapter = TypeAdapter(ChatStreamEvent)
    agent_adapter = TypeAdapter(AgentStreamEvent)
    assert isinstance(
        chat_adapter.validate_python({"type": "text_delta", "text": "a"}),
        TextDeltaEvent,
    )
    assert isinstance(
        agent_adapter.validate_python(
            {
                "type": "agent_completed",
                "response": {"content": "ok"},
            }
        ),
        AgentCompletedEvent,
    )


def test_error_hierarchy_defaults_and_metadata() -> None:
    cases: list[tuple[type[LLMError], LLMErrorCategory, bool]] = [
        (LLMError, LLMErrorCategory.PROVIDER, False),
        (LLMConfigurationError, LLMErrorCategory.CONFIGURATION, False),
        (LLMMissingDependencyError, LLMErrorCategory.MISSING_DEPENDENCY, False),
        (LLMUnsupportedProviderError, LLMErrorCategory.UNSUPPORTED_CAPABILITY, False),
        (LLMUnsupportedCapabilityError, LLMErrorCategory.UNSUPPORTED_CAPABILITY, False),
        (LLMValidationError, LLMErrorCategory.VALIDATION, False),
        (LLMAuthenticationError, LLMErrorCategory.AUTHENTICATION, False),
        (LLMRateLimitError, LLMErrorCategory.RATE_LIMIT, True),
        (LLMTimeoutError, LLMErrorCategory.TIMEOUT, True),
        (LLMConnectionError, LLMErrorCategory.CONNECTION, True),
        (LLMServerError, LLMErrorCategory.SERVER_ERROR, True),
        (LLMProviderError, LLMErrorCategory.PROVIDER, False),
        (LLMContentPolicyError, LLMErrorCategory.CONTENT_POLICY, False),
        (LLMStructuredOutputError, LLMErrorCategory.STRUCTURED_OUTPUT, True),
        (LLMToolError, LLMErrorCategory.TOOL, False),
        (LLMToolNotFoundError, LLMErrorCategory.TOOL, False),
        (LLMDuplicateToolError, LLMErrorCategory.TOOL, False),
        (LLMToolPermissionError, LLMErrorCategory.TOOL, False),
        (LLMAgentLimitError, LLMErrorCategory.AGENT_LIMIT, False),
        (LLMApprovalRequiredError, LLMErrorCategory.APPROVAL, False),
        (LLMCancelledError, LLMErrorCategory.CANCELLED, False),
        (LLMSessionError, LLMErrorCategory.SESSION, False),
        (LLMTracingError, LLMErrorCategory.OBSERVABILITY, False),
    ]
    for cls, category, retryable in cases:
        error = cls("safe message", context={"operation": "chat"})
        assert type(error).category is category
        assert error.category is category
        assert error.retryable is retryable
        assert str(error) == "safe message"
        assert error.context == {"operation": "chat"}
    overridden = LLMTimeoutError("x", retryable=False)
    assert overridden.retryable is False


def test_provider_conformance_report() -> None:
    report = ProviderConformanceReport(provider_id="openai")
    assert report.passed is False
    assert report.failed_names == []
    result_ok = ProviderConformanceCheckResult(name="capabilities", passed=True, message="ok")
    result_bad = ProviderConformanceCheckResult(name="model", passed=False, message="failed")
    report2 = ProviderConformanceReport(
        provider_id="openai", results=[result_ok, result_bad]
    )
    assert report2.passed is False
    assert report2.failed_names == ["model"]
    report3 = ProviderConformanceReport(provider_id="openai", results=[result_ok])
    assert report3.passed is True
    assert report3.failed_names == []
    with pytest.raises(ValidationError):
        ProviderConformanceCheckResult(name="x", passed=True, message="")

