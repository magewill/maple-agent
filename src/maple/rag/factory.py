from __future__ import annotations

from collections.abc import Callable

from .backend import RagBackend
from .config import RagSettings, load_rag_settings
from .registry import BackendRegistry

DEFAULT_MEMORY_DIMENSION = 64


class RagFactory:
    """RAG 后端注册表与检索后端构造工厂。"""

    def __init__(
        self,
        *,
        settings_loader: Callable[[], RagSettings] | None = None,
        registry_factory: Callable[[], BackendRegistry] | None = None,
    ) -> None:
        self._settings_loader = settings_loader
        self._registry_factory = registry_factory

    def _load_settings(self) -> RagSettings:
        if self._settings_loader is not None:
            return self._settings_loader()
        return load_rag_settings()

    def _registry(self) -> BackendRegistry:
        if self._registry_factory is not None:
            return self._registry_factory()
        return self.create_builtin_registry()

    def load_memory_backend(self, settings: RagSettings) -> RagBackend:
        """按需加载内置内存参考后端。"""
        from .backends.memory import MemoryRagBackend

        dimension = (
            settings.embedding_dimension
            if settings.embedding_dimension is not None
            else DEFAULT_MEMORY_DIMENSION
        )
        return MemoryRagBackend(default_dimension=dimension)

    def create_builtin_registry(self) -> BackendRegistry:
        """创建内置后端注册表；适配器模块仅在 loader 被调用时导入。"""
        registry = BackendRegistry()
        registry.register("memory", self.load_memory_backend)
        return registry

    def create_backend(
        self,
        settings: RagSettings | None = None,
        *,
        registry: BackendRegistry | None = None,
    ) -> RagBackend:
        """按配置与注册表创建检索后端。"""
        resolved = settings or self._load_settings()
        active_registry = registry or self._registry()
        return active_registry.create(resolved)


_DEFAULT_FACTORY = RagFactory()


def create_builtin_registry() -> BackendRegistry:
    """兼容入口：委托 `RagFactory.create_builtin_registry`。"""
    return _DEFAULT_FACTORY.create_builtin_registry()


def create_backend(
    settings: RagSettings | None = None,
    *,
    registry: BackendRegistry | None = None,
) -> RagBackend:
    """兼容入口：委托 `RagFactory.create_backend`，保留模块级工厂钩子。"""
    return RagFactory(
        settings_loader=load_rag_settings,
        registry_factory=create_builtin_registry,
    ).create_backend(settings, registry=registry)
