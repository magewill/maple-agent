from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .errors import LLMErrorCategory

StructuredT = TypeVar("StructuredT", bound=BaseModel)


class ChatMessage(BaseModel):
    """一条对话消息。"""

    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant", "system"] = Field(description="消息角色")
    content: str = Field(min_length=1, description="消息内容")


class ChatRequest(BaseModel):
    """对话或 Agent 请求。"""

    model_config = ConfigDict(frozen=True)

    prompt: str = Field(min_length=1, description="本次用户输入")
    history: list[ChatMessage] = Field(
        default_factory=list, description="历史消息列表"
    )
    system_prompt: str | None = Field(
        default=None, description="可选系统提示；提供时不得为空白"
    )

    @field_validator("system_prompt")
    @classmethod
    def _validate_system_prompt(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("system_prompt 不能为空白")
        return value


class TokenUsage(BaseModel):
    """模型用量信息。"""

    model_config = ConfigDict(frozen=True)

    input_tokens: int | None = Field(default=None, ge=0, description="输入 token 数")
    output_tokens: int | None = Field(default=None, ge=0, description="输出 token 数")
    total_tokens: int | None = Field(default=None, ge=0, description="总 token 数")


class ChatResponse(BaseModel):
    """对话或 Agent 回复。"""

    model_config = ConfigDict(frozen=True)

    content: str = Field(description="助手回复文本")
    finish_reason: str | None = Field(default=None, description="结束原因")
    usage: TokenUsage | None = Field(default=None, description="用量信息")
    model: str | None = Field(default=None, description="模型名称（可确定时）")
    provider: str | None = Field(default=None, description="提供方标识（可确定时）")


class ProviderCapability(StrEnum):
    """提供方能力标识。"""

    TOOL_CALLING = "tool_calling"
    STRUCTURED_OUTPUT = "structured_output"
    STREAMING = "streaming"
    TIMEOUT = "timeout"


class ProviderCapabilities(BaseModel):
    """模型提供方能力声明。"""

    model_config = ConfigDict(frozen=True)

    provider_id: str = Field(min_length=1, description="提供方标识（小写）")
    supported: bool = Field(default=True, description="是否可实际提供模型服务")
    supports_tool_calling: bool = Field(default=False, description="是否支持工具调用")
    supports_structured_output: bool = Field(default=False, description="是否支持结构化输出")
    supports_streaming: bool = Field(default=False, description="是否支持流式输出")
    supports_timeout: bool = Field(default=False, description="是否应用显式超时")
    reason: str | None = Field(default=None, description="不支持或受限原因")
    alternative: str | None = Field(default=None, description="替代方案或建议")

    @field_validator("provider_id")
    @classmethod
    def _normalize_provider_id(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("provider_id 不能为空白")
        return normalized

    @model_validator(mode="after")
    def _validate_capability_invariants(self) -> ProviderCapabilities:
        if not self.supported:
            if (
                self.supports_tool_calling
                or self.supports_structured_output
                or self.supports_streaming
                or self.supports_timeout
            ):
                raise ValueError("不受支持的提供方不能声明任何能力为 True")
            if self.reason is None or not self.reason.strip():
                raise ValueError("不受支持的提供方必须提供 reason")
        return self

    def supports_capability(self, capability: ProviderCapability) -> bool:
        """查询是否声明支持指定能力。"""
        if not self.supported:
            return False
        mapping = {
            ProviderCapability.TOOL_CALLING: self.supports_tool_calling,
            ProviderCapability.STRUCTURED_OUTPUT: self.supports_structured_output,
            ProviderCapability.STREAMING: self.supports_streaming,
            ProviderCapability.TIMEOUT: self.supports_timeout,
        }
        return mapping[capability]

    def supported_capability_names(self) -> list[str]:
        """返回已声明支持的能力标识列表。"""
        return [
            capability.value
            for capability in ProviderCapability
            if self.supports_capability(capability)
        ]


class ToolDeclaration(BaseModel):
    """工具副作用与授权范围声明。"""

    model_config = ConfigDict(frozen=True)

    side_effect: bool = Field(
        default=True, description="是否产生副作用；未声明按潜在副作用处理"
    )
    required_scopes: tuple[str, ...] = Field(
        default=(), description="执行工具所需的授权范围"
    )

    @field_validator("required_scopes")
    @classmethod
    def _normalize_scopes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized: list[str] = []
        for item in value:
            scope = item.strip()
            if not scope:
                raise ValueError("required_scopes 不能包含空白范围")
            if scope not in normalized:
                normalized.append(scope)
        return tuple(normalized)


class ToolPolicy(BaseModel):
    """工具允许/拒绝与授权范围策略。"""

    model_config = ConfigDict(frozen=True)

    allowed_tools: frozenset[str] | None = Field(
        default=None, description="允许使用的工具名集合；None 表示不限制"
    )
    denied_tools: frozenset[str] = Field(
        default_factory=frozenset, description="显式禁止的工具名集合"
    )
    granted_scopes: frozenset[str] = Field(
        default_factory=frozenset, description="调用方已授予的权限范围"
    )

    @field_validator("allowed_tools", "denied_tools", "granted_scopes")
    @classmethod
    def _normalize_names(cls, value: frozenset[str] | None) -> frozenset[str] | None:
        if value is None:
            return None
        normalized: set[str] = set()
        for item in value:
            name = item.strip()
            if not name:
                raise ValueError("工具策略名称不能为空白")
            normalized.add(name)
        return frozenset(normalized)

    def is_allowed(self, tool_name: str, declaration: ToolDeclaration) -> bool:
        """判断工具是否被策略允许执行。"""
        if tool_name in self.denied_tools:
            return False
        if self.allowed_tools is not None and tool_name not in self.allowed_tools:
            return False
        return set(declaration.required_scopes).issubset(self.granted_scopes)


class ToolResult(BaseModel):
    """工具执行结果。"""

    model_config = ConfigDict(frozen=True)

    tool_name: str = Field(min_length=1, description="工具名称")
    content: str = Field(description="工具输出文本或脱敏后的安全错误消息")
    is_error: bool = Field(default=False, description="是否为工具执行错误")
    tool_call_id: str | None = Field(default=None, description="模型工具调用标识")
    error_category: LLMErrorCategory | None = Field(
        default=None, description="失败时的错误类别"
    )
    retryable: bool = Field(default=False, description="失败时是否可重试")
    duration_ms: float | None = Field(default=None, ge=0, description="执行耗时（毫秒）")

    @model_validator(mode="after")
    def _validate_result(self) -> ToolResult:
        if self.is_error and self.error_category is None:
            raise ValueError("is_error=True 时必须提供 error_category")
        if self.retryable and not self.is_error:
            raise ValueError("成功结果不能标记 retryable=True")
        return self


ToolCallStatus = Literal["success", "error", "pending_approval", "rejected"]


class ToolCallRecord(BaseModel):
    """Agent 运行中的一次工具调用记录。"""

    model_config = ConfigDict(frozen=True)

    tool_name: str = Field(min_length=1, description="工具名称")
    tool_call_id: str = Field(min_length=1, description="工具调用标识")
    arguments_summary: str = Field(description="安全截断的参数摘要")
    status: ToolCallStatus = Field(description="调用状态")
    result_summary: str | None = Field(default=None, description="结果摘要")
    error_category: LLMErrorCategory | None = Field(
        default=None, description="失败或拒绝时的错误类别"
    )
    duration_ms: float | None = Field(default=None, ge=0, description="执行耗时（毫秒）")

    @model_validator(mode="after")
    def _validate_error_category(self) -> ToolCallRecord:
        if self.status in ("error", "rejected") and self.error_category is None:
            raise ValueError("error/rejected 状态必须提供 error_category")
        return self


class ApprovalRequest(BaseModel):
    """等待调用方决定的副作用工具审批请求。"""

    model_config = ConfigDict(frozen=True)

    tool_name: str = Field(min_length=1, description="工具名称")
    tool_call_id: str = Field(min_length=1, description="工具调用标识")
    arguments_summary: str = Field(description="安全截断的参数摘要")
    status: Literal["pending"] = Field(default="pending", description="审批状态")


ApprovalDecisionType = Literal["approve", "reject"]


class ApprovalDecision(BaseModel):
    """调用方对单个待审批工具的批准或拒绝决定。"""

    model_config = ConfigDict(frozen=True)

    tool_call_id: str = Field(min_length=1, description="对应的工具调用标识")
    decision: ApprovalDecisionType = Field(description="批准或拒绝")
    reason: str | None = Field(default=None, description="拒绝原因（可选）")

    @classmethod
    def for_pending(
        cls,
        pending_approvals: Sequence[ApprovalRequest],
        *,
        approve: bool,
        reason: str | None = None,
    ) -> list[ApprovalDecision]:
        """为全部待审批项生成统一批准或拒绝决定。"""
        decision: ApprovalDecisionType = "approve" if approve else "reject"
        decision_reason = None if approve else reason
        return [
            cls(
                tool_call_id=item.tool_call_id,
                decision=decision,
                reason=decision_reason,
            )
            for item in pending_approvals
        ]


AgentRunStatus = Literal["completed", "awaiting_approval"]


class AgentResponse(BaseModel, Generic[StructuredT]):
    """一次 Agent 运行的结果。"""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    content: str = Field(default="", description="最终助手回复文本")
    status: AgentRunStatus = Field(default="completed", description="运行状态")
    session_id: str | None = Field(default=None, description="会话标识")
    tool_calls: list[ToolCallRecord] = Field(
        default_factory=list, description="本次运行的工具调用记录"
    )
    pending_approvals: list[ApprovalRequest] = Field(
        default_factory=list, description="待审批项"
    )
    structured_output: StructuredT | None = Field(
        default=None, description="经校验的强类型结构化结果"
    )
    finish_reason: str | None = Field(default=None, description="最后一条助手消息结束原因")
    usage: TokenUsage | None = Field(default=None, description="本次运行用量聚合")
    model: str | None = Field(default=None, description="模型名称（可确定时）")
    provider: str | None = Field(default=None, description="提供方标识（可确定时）")

    @model_validator(mode="after")
    def _validate_status(self) -> AgentResponse[StructuredT]:
        if self.status == "awaiting_approval":
            if not self.pending_approvals:
                raise ValueError("awaiting_approval 状态必须包含待审批项")
            pending_ids = {item.tool_call_id for item in self.pending_approvals}
            pending_records = {
                record.tool_call_id
                for record in self.tool_calls
                if record.status == "pending_approval"
            }
            if not pending_ids.issubset(pending_records):
                raise ValueError("待审批项必须对应 pending_approval 工具调用记录")
        elif self.pending_approvals:
            raise ValueError("completed 状态不得包含待审批项")
        return self


class SessionState(BaseModel):
    """可持久化/可替换会话存储中的会话状态。"""

    model_config = ConfigDict(frozen=True)

    session_id: str = Field(min_length=1, description="会话标识")
    messages: list[dict[str, Any]] = Field(
        default_factory=list, description="序列化后的 LangChain 消息列表"
    )
    pending_approvals: list[ApprovalRequest] = Field(
        default_factory=list, description="当前待审批项"
    )


class TextDeltaEvent(BaseModel):
    """模型增量文本事件。"""

    model_config = ConfigDict(frozen=True)

    type: Literal["text_delta"] = "text_delta"
    text: str = Field(min_length=1, description="增量文本块")


class ToolStartEvent(BaseModel):
    """工具开始执行事件。"""

    model_config = ConfigDict(frozen=True)

    type: Literal["tool_start"] = "tool_start"
    tool_name: str = Field(min_length=1, description="工具名称")
    tool_call_id: str = Field(min_length=1, description="工具调用标识")
    arguments_summary: str = Field(description="安全截断的参数摘要")


class ToolResultEvent(BaseModel):
    """单个工具结果事件。"""

    model_config = ConfigDict(frozen=True)

    type: Literal["tool_result"] = "tool_result"
    tool_name: str = Field(min_length=1, description="工具名称")
    tool_call_id: str = Field(min_length=1, description="工具调用标识")
    status: Literal["success", "error"] = Field(description="结果状态")
    content_summary: str = Field(description="脱敏截断的结果摘要")
    error_category: LLMErrorCategory | None = Field(
        default=None, description="失败时的错误类别"
    )

    @model_validator(mode="after")
    def _validate_error_status(self) -> ToolResultEvent:
        if self.status == "error" and self.error_category is None:
            raise ValueError("error 状态必须提供 error_category")
        return self


class ApprovalRequiredEvent(BaseModel):
    """Agent 流因副作用工具暂停时的声明事件。"""

    model_config = ConfigDict(frozen=True)

    type: Literal["approval_required"] = "approval_required"
    pending_approvals: list[ApprovalRequest] = Field(
        min_length=1, description="待审批项列表"
    )


class ChatCompletedEvent(BaseModel):
    """流式对话完成事件。"""

    model_config = ConfigDict(frozen=True)

    type: Literal["chat_completed"] = "chat_completed"
    response: ChatResponse = Field(description="聚合后的对话响应")


class AgentCompletedEvent(BaseModel):
    """流式 Agent 完成事件。"""

    model_config = ConfigDict(frozen=True)

    type: Literal["agent_completed"] = "agent_completed"
    response: AgentResponse[Any] = Field(description="聚合后的 Agent 响应")


ChatStreamEvent = TextDeltaEvent | ChatCompletedEvent
AgentStreamEvent = (
    TextDeltaEvent
    | ToolStartEvent
    | ToolResultEvent
    | ApprovalRequiredEvent
    | AgentCompletedEvent
)


class AgentConformanceCheckResult(BaseModel):
    """Agent 能力一致性检查单项结果。"""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1, description="检查项名称")
    passed: bool = Field(description="是否通过")
    message: str = Field(min_length=1, description="通过说明或失败原因")
    duration_ms: float | None = Field(
        default=None, ge=0, description="执行耗时（毫秒）"
    )
    error_type: str | None = Field(default=None, description="失败异常类型名")
    error_category: LLMErrorCategory | None = Field(
        default=None, description="失败时的 LLM 错误类别"
    )
    retryable: bool | None = Field(default=None, description="失败是否可重试")

    @model_validator(mode="after")
    def _validate_diagnostics(self) -> AgentConformanceCheckResult:
        if self.passed and (
            self.error_type is not None
            or self.error_category is not None
            or self.retryable is not None
        ):
            raise ValueError("通过结果不能携带错误诊断字段")
        if self.retryable is not None and self.error_category is None:
            raise ValueError("retryable 必须与 error_category 同时提供")
        return self


class AgentConformanceReport(BaseModel):
    """Agent 能力一致性检查报告。"""

    model_config = ConfigDict(frozen=True)

    model: str | None = Field(default=None, description="模型名称")
    provider: str | None = Field(default=None, description="提供方标识")
    results: list[AgentConformanceCheckResult] = Field(
        default_factory=list, description="按执行顺序排列的检查结果"
    )

    @property
    def passed(self) -> bool:
        """结果非空且全部通过时返回 True；空报告返回 False。"""
        return bool(self.results) and all(result.passed for result in self.results)

    @property
    def failed_names(self) -> list[str]:
        """未通过的检查项名称。"""
        return [result.name for result in self.results if not result.passed]

    @property
    def passed_count(self) -> int:
        """通过检查项数量。"""
        return sum(1 for result in self.results if result.passed)

    @property
    def failed_count(self) -> int:
        """未通过检查项数量。"""
        return sum(1 for result in self.results if not result.passed)

    def failures(self) -> list[AgentConformanceCheckResult]:
        """返回未通过检查项的完整结果，用于失败详情汇总。"""
        return [result for result in self.results if not result.passed]


class ProviderConformanceCheckResult(BaseModel):
    """提供方一致性检查单项结果。"""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1, description="检查项名称")
    passed: bool = Field(description="是否通过")
    message: str = Field(min_length=1, description="通过说明或失败原因")


class ProviderConformanceReport(BaseModel):
    """提供方一致性检查报告。"""

    model_config = ConfigDict(frozen=True)

    provider_id: str = Field(min_length=1, description="提供方标识")
    results: list[ProviderConformanceCheckResult] = Field(
        default_factory=list, description="按执行顺序排列的检查结果"
    )

    @property
    def passed(self) -> bool:
        """是否全部检查通过。"""
        return bool(self.results) and all(result.passed for result in self.results)

    @property
    def failed_names(self) -> list[str]:
        """未通过的检查项名称。"""
        return [result.name for result in self.results if not result.passed]
