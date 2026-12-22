from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from .config import LLMSettings, load_settings
from .contracts import ProviderCapabilities
from .provider import ProviderAdapter
from .registry import ProviderRegistry


def _load_openai_provider() -> ProviderAdapter:
    from .providers.openai import OpenAIProvider

    return OpenAIProvider()


def _load_gemini_provider() -> ProviderAdapter:
    from .providers.gemini import GeminiProvider

    return GeminiProvider()


def create_builtin_provider_registry() -> ProviderRegistry:
    """创建内置提供方注册表（适配器仅在被加载时导入）。"""
    registry = ProviderRegistry()
    registry.register("openai", _load_openai_provider)
    registry.register("gemini", _load_gemini_provider)
    return registry


def create_llm(
    settings: LLMSettings | None = None,
    *,
    registry: ProviderRegistry | None = None,
) -> BaseChatModel:
    """创建模型客户端；模型与提供方选择集中在此工厂和配置层。"""
    resolved = settings or load_settings()
    active_registry = registry or create_builtin_provider_registry()
    return active_registry.create_model(resolved)


def get_provider_capabilities(
    settings: LLMSettings | None = None,
    *,
    registry: ProviderRegistry | None = None,
) -> ProviderCapabilities:
    """按配置返回所选提供方的能力声明。"""
    resolved = settings or load_settings()
    active_registry = registry or create_builtin_provider_registry()
    return active_registry.get_capabilities(resolved.provider)
