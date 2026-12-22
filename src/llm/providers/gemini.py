from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from ..config import LLMSettings
from ..contracts import ProviderCapabilities
from ..errors import (
    LLMConnectionError,
    LLMError,
    LLMProviderError,
    LLMTimeoutError,
    LLMUnsupportedProviderError,
)

GEMINI_UNSUPPORTED_REASON = (
    "已安装的 langchain-gemini 0.1.1 不提供模型实现，当前不受支持"
)
GEMINI_ALTERNATIVE = (
    "请使用 openai 提供方，或在修订宪法依赖约束后单独立项接入真实 Gemini 集成"
)


class GeminiProvider:
    """Gemini 已知但不受支持的提供方声明（不导入 langchain_gemini）。"""

    _CAPABILITIES = ProviderCapabilities(
        provider_id="gemini",
        supported=False,
        supports_tool_calling=False,
        supports_structured_output=False,
        supports_streaming=False,
        supports_timeout=False,
        reason=GEMINI_UNSUPPORTED_REASON,
        alternative=GEMINI_ALTERNATIVE,
    )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._CAPABILITIES

    def create_model(self, settings: LLMSettings) -> BaseChatModel:
        raise LLMUnsupportedProviderError(
            f"模型提供方 {settings.provider} 当前不受支持: {GEMINI_UNSUPPORTED_REASON}",
            context={"provider_id": settings.provider},
        )

    def classify_error(self, exc: Exception) -> LLMError:
        if isinstance(exc, LLMError):
            return exc
        if isinstance(exc, TimeoutError):
            return LLMTimeoutError("模型调用超时")
        if isinstance(exc, ConnectionError):
            return LLMConnectionError("模型服务连接失败")
        return LLMProviderError("模型调用失败")
