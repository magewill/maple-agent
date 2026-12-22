from __future__ import annotations

from collections.abc import Callable

from langchain_core.language_models import BaseChatModel

from .config import LLMSettings
from .contracts import ProviderCapabilities, ProviderCapability
from .errors import (
    LLMConfigurationError,
    LLMError,
    LLMMissingDependencyError,
    LLMUnsupportedProviderError,
)
from .provider import ProviderAdapter, ensure_capability

ProviderLoader = Callable[[], ProviderAdapter]


class ProviderRegistry:
    """模型提供方标识、能力声明与懒加载适配器注册表。"""

    def __init__(self) -> None:
        self._loaders: dict[str, ProviderLoader] = {}

    @staticmethod
    def normalize_id(provider_id: str) -> str:
        """规范化提供方标识：去首尾空白并转小写。"""
        normalized = provider_id.strip().lower()
        if not normalized:
            raise LLMConfigurationError("提供方标识不能为空白")
        return normalized

    def register(self, provider_id: str, loader: ProviderLoader) -> None:
        """登记提供方标识与懒加载适配器构造器。"""
        normalized = self.normalize_id(provider_id)
        if normalized in self._loaders:
            raise LLMConfigurationError(f"提供方标识重复注册: {normalized}")
        self._loaders[normalized] = loader

    def ids(self) -> list[str]:
        """按升序返回已登记提供方标识。"""
        return sorted(self._loaders)

    def _load_adapter(self, provider_id: str) -> ProviderAdapter:
        loader = self._loaders[provider_id]
        try:
            adapter = loader()
        except (ImportError, ModuleNotFoundError) as exc:
            missing = getattr(exc, "name", None) or "未知依赖"
            raise LLMMissingDependencyError(
                f"提供方 {provider_id} 缺少运行时依赖: {missing}"
            ) from exc
        except LLMError:
            raise
        except Exception as exc:
            raise LLMConfigurationError(
                f"加载提供方 {provider_id} 失败: {type(exc).__name__}"
            ) from exc
        try:
            is_adapter = isinstance(adapter, ProviderAdapter)
        except Exception as exc:  # noqa: BLE001 适配器属性异常统一映射
            raise LLMConfigurationError(
                f"读取提供方 {provider_id} 适配器失败: {type(exc).__name__}"
            ) from exc
        if not is_adapter:
            raise LLMConfigurationError(
                f"提供方 {provider_id} 适配器未实现 ProviderAdapter 协议"
            )
        try:
            capabilities = adapter.capabilities
        except Exception as exc:  # noqa: BLE001 适配器能力声明异常统一映射
            raise LLMConfigurationError(
                f"读取提供方 {provider_id} 能力声明失败: {type(exc).__name__}"
            ) from exc
        if not isinstance(capabilities, ProviderCapabilities):
            raise LLMConfigurationError(
                f"提供方 {provider_id} 能力声明类型无效"
            )
        if capabilities.provider_id != provider_id:
            raise LLMConfigurationError(
                f"提供方 {provider_id} 的能力声明 provider_id 不一致: "
                f"{capabilities.provider_id}"
            )
        return adapter

    def get_adapter(self, provider_id: str) -> ProviderAdapter:
        """按标识获取适配器；未知标识列出可用提供方。"""
        normalized = self.normalize_id(provider_id)
        if normalized not in self._loaders:
            available = ", ".join(self.supported_ids()) or "无"
            raise LLMUnsupportedProviderError(
                f"不支持的模型提供方: {normalized}；可用提供方: {available}",
                context={"provider_id": normalized},
            )
        return self._load_adapter(normalized)

    def get_capabilities(self, provider_id: str) -> ProviderCapabilities:
        """返回提供方声明的能力（包括已知但不受支持的声明）。"""
        return self.get_adapter(provider_id).capabilities

    def supported_ids(self) -> list[str]:
        """返回当前可实际提供服务的提供方标识（跳过不支持/缺依赖项）。"""
        supported: list[str] = []
        for provider_id in self.ids():
            try:
                capabilities = self.get_capabilities(provider_id)
            except LLMError:
                continue
            if capabilities.supported:
                supported.append(provider_id)
        return supported

    def classify_error(self, provider_id: str, exc: Exception) -> LLMError:
        """经提供方适配器分类异常；适配器不可用或分类失败时退回安全兜底错误。"""
        if isinstance(exc, LLMError):
            return exc
        try:
            adapter = self.get_adapter(provider_id)
            classified = adapter.classify_error(exc)
        except Exception:  # noqa: BLE001 适配器异常分类失败不得穿透边界
            return _generic_error(exc)
        if isinstance(classified, LLMError):
            return classified
        return _generic_error(exc)

    def create_model(self, settings: LLMSettings) -> BaseChatModel:
        """按配置创建模型；未注册/不受支持/缺依赖在触达外部前快速失败。"""
        normalized = self.normalize_id(settings.provider)
        if normalized not in self._loaders:
            available = ", ".join(self.supported_ids()) or "无"
            raise LLMUnsupportedProviderError(
                f"不支持的模型提供方: {normalized}；可用提供方: {available}",
                context={"provider_id": normalized},
            )
        adapter = self._load_adapter(normalized)
        capabilities = adapter.capabilities
        if not capabilities.supported:
            available = ", ".join(self.supported_ids()) or "无"
            reason = capabilities.reason or "未说明原因"
            raise LLMUnsupportedProviderError(
                f"模型提供方 {normalized} 当前不受支持: {reason}；可用提供方: {available}",
                context={"provider_id": normalized},
            )
        ensure_capability(capabilities, ProviderCapability.TIMEOUT, operation="create_model")
        try:
            return adapter.create_model(settings)
        except (ImportError, ModuleNotFoundError) as exc:
            missing = getattr(exc, "name", None) or "未知依赖"
            raise LLMMissingDependencyError(
                f"提供方 {normalized} 缺少运行时依赖: {missing}"
            ) from exc
        except LLMError:
            raise
        except Exception as exc:
            raise LLMConfigurationError(
                f"创建模型提供方 {normalized} 失败: {type(exc).__name__}"
            ) from exc


def _generic_error(exc: Exception) -> LLMError:
    from .errors import LLMConnectionError, LLMProviderError, LLMTimeoutError

    if isinstance(exc, TimeoutError):
        return LLMTimeoutError("模型调用超时")
    if isinstance(exc, ConnectionError):
        return LLMConnectionError("模型服务连接失败")
    return LLMProviderError("模型调用失败")
