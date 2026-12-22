from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from ..config import LLMSettings
from ..contracts import ProviderCapabilities
from ..errors import (
    LLMAuthenticationError,
    LLMConnectionError,
    LLMContentPolicyError,
    LLMError,
    LLMProviderError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
    LLMValidationError,
)


class OpenAIProvider:
    """OpenAI 兼容提供方适配器（经 langchain-openai 接入）。"""

    _CAPABILITIES = ProviderCapabilities(
        provider_id="openai",
        supported=True,
        supports_tool_calling=True,
        supports_structured_output=True,
        supports_streaming=True,
        supports_timeout=True,
    )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._CAPABILITIES

    def create_model(self, settings: LLMSettings) -> BaseChatModel:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.model,
            base_url=settings.base_url,
            api_key=settings.api_key,
            timeout=settings.timeout_seconds,
            max_retries=0,
            stream_usage=True,
        )

    def classify_error(self, exc: Exception) -> LLMError:
        if isinstance(exc, LLMError):
            return exc
        if isinstance(exc, (TimeoutError,)):
            return LLMTimeoutError("模型调用超时")
        if isinstance(exc, ConnectionError):
            return LLMConnectionError("模型服务连接失败")

        try:
            import openai
        except ImportError:
            return LLMProviderError("模型调用失败")

        if isinstance(exc, openai.APITimeoutError):
            return LLMTimeoutError("模型调用超时")
        if isinstance(exc, openai.RateLimitError):
            return LLMRateLimitError("模型服务限流或配额不足")
        if isinstance(
            exc, (openai.AuthenticationError, openai.PermissionDeniedError, openai.OAuthError)
        ):
            return LLMAuthenticationError("模型服务认证或授权失败")
        if isinstance(exc, openai.APIConnectionError):
            return LLMConnectionError("模型服务连接失败")
        if isinstance(exc, openai.ContentFilterFinishReasonError):
            return LLMContentPolicyError("模型服务因内容策略拒绝该请求")
        if isinstance(exc, openai.BadRequestError):
            if _looks_like_content_policy(exc):
                return LLMContentPolicyError("模型服务因内容策略拒绝该请求")
            return LLMValidationError("模型服务拒绝请求参数")
        if isinstance(exc, openai.UnprocessableEntityError):
            return LLMValidationError("模型服务拒绝请求参数")
        if isinstance(exc, openai.APIStatusError):
            status_code = getattr(exc, "status_code", None)
            if status_code == 408:
                return LLMTimeoutError("模型调用超时")
            if status_code == 429:
                return LLMRateLimitError("模型服务限流或配额不足")
            if status_code in (401, 403):
                return LLMAuthenticationError("模型服务认证或授权失败")
            if isinstance(status_code, int) and status_code >= 500:
                return LLMServerError("模型服务暂时不可用")
            return LLMProviderError("模型服务返回错误")
        return LLMProviderError("模型调用失败")


def _looks_like_content_policy(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    body = getattr(exc, "body", None)
    text = f"{code} {body}".lower()
    return "content" in text and ("policy" in text or "filter" in text)
