from __future__ import annotations

from typing import Protocol, runtime_checkable

from langchain_core.language_models import BaseChatModel

from .config import LLMSettings
from .contracts import ProviderCapabilities, ProviderCapability
from .errors import LLMError, LLMUnsupportedCapabilityError


@runtime_checkable
class ProviderAdapter(Protocol):
    """模型提供方适配器协议。"""

    @property
    def capabilities(self) -> ProviderCapabilities:
        """如实声明提供方标识、可用性与支持能力。"""
        ...

    def create_model(self, settings: LLMSettings) -> BaseChatModel:
        """按已校验配置创建模型客户端；不得在此发起网络请求。"""
        ...

    def classify_error(self, exc: Exception) -> LLMError:
        """将提供方/SDK 异常转换为脱敏类型化 LLMError。"""
        ...


def ensure_capability(
    capabilities: ProviderCapabilities | None,
    capability: ProviderCapability,
    *,
    operation: str,
) -> None:
    """在调用前校验提供方能力声明；注入模型未声明能力时跳过校验。"""
    if capabilities is None or capabilities.supports_capability(capability):
        return
    supported = ", ".join(capabilities.supported_capability_names()) or "无"
    raise LLMUnsupportedCapabilityError(
        f"提供方 {capabilities.provider_id} 不支持 {capability.value} 能力"
        f"（操作: {operation}）；已支持能力: {supported}",
        context={
            "provider_id": capabilities.provider_id,
            "capability": capability.value,
            "operation": operation,
        },
    )
