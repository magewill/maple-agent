from __future__ import annotations

from collections.abc import Callable

from langchain_core.language_models import BaseChatModel

from .config import LLMSettings, load_settings
from .contracts import ProviderCapabilities
from .provider import ProviderAdapter
from .registry import ProviderRegistry


class ProviderFactory:
    """提供方注册表与模型客户端构造工厂。"""

    def __init__(
        self,
        *,
        settings_loader: Callable[[], LLMSettings] | None = None,
        registry_factory: Callable[[], ProviderRegistry] | None = None,
    ) -> None:
        self._settings_loader = settings_loader
        self._registry_factory = registry_factory

    def _load_settings(self) -> LLMSettings:
        if self._settings_loader is not None:
            return self._settings_loader()
        return load_settings()

    def _registry(self) -> ProviderRegistry:
        if self._registry_factory is not None:
            return self._registry_factory()
        return self.create_builtin_provider_registry()

    def load_openai_provider(self) -> ProviderAdapter:
        """按需加载 OpenAI 提供方适配器。"""
        from .providers.openai import OpenAIProvider

        return OpenAIProvider()

    def load_gemini_provider(self) -> ProviderAdapter:
        """按需加载 Gemini 未支持声明适配器。"""
        from .providers.gemini import GeminiProvider

        return GeminiProvider()

    def create_builtin_provider_registry(self) -> ProviderRegistry:
        """创建内置提供方注册表（适配器仅在被加载时导入）。"""
        registry = ProviderRegistry()
        registry.register("openai", self.load_openai_provider)
        registry.register("gemini", self.load_gemini_provider)
        return registry

    def create_llm(
        self,
        settings: LLMSettings | None = None,
        *,
        registry: ProviderRegistry | None = None,
    ) -> BaseChatModel:
        """创建模型客户端；模型与提供方选择集中在此工厂和配置层。"""
        resolved = settings or self._load_settings()
        active_registry = registry or self._registry()
        return active_registry.create_model(resolved)

    def get_provider_capabilities(
        self,
        settings: LLMSettings | None = None,
        *,
        registry: ProviderRegistry | None = None,
    ) -> ProviderCapabilities:
        """按配置返回所选提供方的能力声明。"""
        resolved = settings or self._load_settings()
        active_registry = registry or self._registry()
        return active_registry.get_capabilities(resolved.provider)


_DEFAULT_FACTORY = ProviderFactory()


def create_builtin_provider_registry() -> ProviderRegistry:
    """兼容入口：委托 `ProviderFactory.create_builtin_provider_registry`。"""
    return _DEFAULT_FACTORY.create_builtin_provider_registry()


def create_llm(
    settings: LLMSettings | None = None,
    *,
    registry: ProviderRegistry | None = None,
) -> BaseChatModel:
    """兼容入口：委托 `ProviderFactory.create_llm`，保留模块级工厂钩子。"""
    return ProviderFactory(
        settings_loader=load_settings,
        registry_factory=create_builtin_provider_registry,
    ).create_llm(settings, registry=registry)


def get_provider_capabilities(
    settings: LLMSettings | None = None,
    *,
    registry: ProviderRegistry | None = None,
) -> ProviderCapabilities:
    """兼容入口：委托 `ProviderFactory.get_provider_capabilities`，保留模块级工厂钩子。"""
    return ProviderFactory(
        settings_loader=load_settings,
        registry_factory=create_builtin_provider_registry,
    ).get_provider_capabilities(settings, registry=registry)
