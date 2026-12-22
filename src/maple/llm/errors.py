from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import override


class LLMErrorCategory(StrEnum):
    """LLM 与 Agent 操作的错误类别。"""

    CONFIGURATION = "configuration"
    MISSING_DEPENDENCY = "missing_dependency"
    UNSUPPORTED_CAPABILITY = "unsupported_capability"
    VALIDATION = "validation"
    AUTHENTICATION = "authentication"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    SERVER_ERROR = "server_error"
    PROVIDER = "provider"
    CONTENT_POLICY = "content_policy"
    STRUCTURED_OUTPUT = "structured_output"
    TOOL = "tool"
    AGENT_LIMIT = "agent_limit"
    APPROVAL = "approval"
    CANCELLED = "cancelled"
    SESSION = "session"
    OBSERVABILITY = "observability"
    MCP = "mcp"


class LLMError(Exception):
    """LLM 领域错误基类；消息不得包含密钥等敏感信息。"""

    category: LLMErrorCategory = LLMErrorCategory.PROVIDER
    default_retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        retryable: bool | None = None,
        context: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = (
            self.default_retryable if retryable is None else retryable
        )
        self.context: dict[str, str] = dict(context) if context else {}

    @override
    def __str__(self) -> str:
        return self.message


class LLMConfigurationError(LLMError):
    """配置缺失、非法或注册信息不一致。"""

    category = LLMErrorCategory.CONFIGURATION
    default_retryable = False


class LLMMissingDependencyError(LLMError):
    """提供方适配器或可选能力（如 MCP）缺少运行时依赖。"""

    category = LLMErrorCategory.MISSING_DEPENDENCY
    default_retryable = False


class LLMUnsupportedProviderError(LLMError):
    """提供方未注册或已知但不受支持（如 Gemini）。"""

    category = LLMErrorCategory.UNSUPPORTED_CAPABILITY
    default_retryable = False


class LLMUnsupportedCapabilityError(LLMError):
    """请求的能力不在提供方声明的能力范围内。"""

    category = LLMErrorCategory.UNSUPPORTED_CAPABILITY
    default_retryable = False


class LLMValidationError(LLMError):
    """请求、参数或审批决定校验失败。"""

    category = LLMErrorCategory.VALIDATION
    default_retryable = False


class LLMAuthenticationError(LLMError):
    """模型服务认证或授权失败。"""

    category = LLMErrorCategory.AUTHENTICATION
    default_retryable = False


class LLMRateLimitError(LLMError):
    """模型服务限流或配额短期超限。"""

    category = LLMErrorCategory.RATE_LIMIT
    default_retryable = True


class LLMTimeoutError(LLMError):
    """模型或工具调用超时。"""

    category = LLMErrorCategory.TIMEOUT
    default_retryable = True


class LLMConnectionError(LLMError):
    """模型服务连接失败。"""

    category = LLMErrorCategory.CONNECTION
    default_retryable = True


class LLMServerError(LLMError):
    """模型服务端错误（如 5xx）。"""

    category = LLMErrorCategory.SERVER_ERROR
    default_retryable = True


class LLMProviderError(LLMError):
    """未归类的模型提供方失败兜底错误。"""

    category = LLMErrorCategory.PROVIDER
    default_retryable = False


class LLMContentPolicyError(LLMError):
    """内容策略或安全过滤拒绝。"""

    category = LLMErrorCategory.CONTENT_POLICY
    default_retryable = False


class LLMStructuredOutputError(LLMError):
    """结构化输出无法解析或不符合模式。"""

    category = LLMErrorCategory.STRUCTURED_OUTPUT
    default_retryable = True


class LLMToolError(LLMError):
    """工具域错误基类。"""

    category = LLMErrorCategory.TOOL
    default_retryable = False


class LLMToolNotFoundError(LLMToolError):
    """工具未注册。"""

    category = LLMErrorCategory.TOOL
    default_retryable = False


class LLMDuplicateToolError(LLMToolError):
    """同名工具重复注册。"""

    category = LLMErrorCategory.TOOL
    default_retryable = False


class LLMToolPermissionError(LLMToolError):
    """工具被策略拒绝或授权范围不足。"""

    category = LLMErrorCategory.TOOL
    default_retryable = False


class LLMAgentLimitError(LLMError):
    """Agent 达到迭代或递归上限。"""

    category = LLMErrorCategory.AGENT_LIMIT
    default_retryable = False


class LLMApprovalRequiredError(LLMError):
    """旧兼容入口遇到需要审批的副作用工具。"""

    category = LLMErrorCategory.APPROVAL
    default_retryable = False


class LLMCancelledError(LLMError):
    """调用被取消。"""

    category = LLMErrorCategory.CANCELLED
    default_retryable = False


class LLMSessionError(LLMError):
    """会话并发冲突、未知会话或审批恢复状态无效。"""

    category = LLMErrorCategory.SESSION
    default_retryable = False


class LLMTracingError(LLMError):
    """追踪鉴权或刷新失败。"""

    category = LLMErrorCategory.OBSERVABILITY
    default_retryable = False


class LLMMcpError(LLMError):
    """MCP 适配器/传输初始化、工具发现与调用失败基类。"""

    category = LLMErrorCategory.MCP
    default_retryable = False


class LLMMcpConnectionError(LLMMcpError):
    """MCP 服务或工具连接失败（网络/进程管道不可用）。"""

    category = LLMErrorCategory.MCP
    default_retryable = True
