from __future__ import annotations

from .backend import RagBackend
from .config import RagSettings, load_rag_settings
from .registry import BackendRegistry

DEFAULT_MEMORY_DIMENSION = 64


def _load_memory_backend(settings: RagSettings) -> RagBackend:
    from .backends.memory import MemoryRagBackend

    dimension = (
        settings.embedding_dimension
        if settings.embedding_dimension is not None
        else DEFAULT_MEMORY_DIMENSION
    )
    return MemoryRagBackend(default_dimension=dimension)


def create_builtin_registry() -> BackendRegistry:
    """创建内置后端注册表；适配器模块仅在 loader 被调用时导入。"""
    registry = BackendRegistry()
    registry.register("memory", _load_memory_backend)
    return registry


def create_backend(
    settings: RagSettings | None = None,
    *,
    registry: BackendRegistry | None = None,
) -> RagBackend:
    """按配置与注册表创建检索后端。"""
    resolved = settings or load_rag_settings()
    active_registry = registry or create_builtin_registry()
    return active_registry.create(resolved)
