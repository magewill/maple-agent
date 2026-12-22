from __future__ import annotations

from collections.abc import Callable

from .backend import RagBackend
from .config import RagSettings
from .errors import (
    RagConfigurationError,
    RagError,
    RagMissingDependencyError,
)

BackendLoader = Callable[[RagSettings], RagBackend]


class BackendRegistry:
    """RAG 后端标识与懒加载工厂注册表。"""

    def __init__(self) -> None:
        self._loaders: dict[str, BackendLoader] = {}

    @staticmethod
    def normalize_id(backend_id: str) -> str:
        """规范化后端标识：去首尾空白并转小写。"""
        normalized = backend_id.strip().lower()
        if not normalized:
            raise RagConfigurationError("后端标识不能为空")
        return normalized

    def register(self, backend_id: str, loader: BackendLoader) -> None:
        """登记后端标识与懒加载构造器；重复或空标识快速失败。"""
        normalized = self.normalize_id(backend_id)
        if normalized in self._loaders:
            raise RagConfigurationError(f"后端标识重复注册: {normalized}")
        self._loaders[normalized] = loader

    def ids(self) -> list[str]:
        """按升序返回已注册后端标识。"""
        return sorted(self._loaders)

    def get(self, backend_id: str) -> BackendLoader:
        """按标识获取构造器；未知标识报错并列出可用后端。"""
        normalized = self.normalize_id(backend_id)
        try:
            return self._loaders[normalized]
        except KeyError as exc:
            available = ", ".join(self.ids()) or "无"
            raise RagConfigurationError(
                f"未注册的 RAG 后端: {normalized}；可用后端: {available}"
            ) from exc

    def create(self, settings: RagSettings) -> RagBackend:
        """按配置创建后端并校验能力声明的 backend_id 一致性。"""
        normalized = self.normalize_id(settings.backend_id)
        loader = self.get(normalized)
        try:
            backend = loader(settings)
        except (ImportError, ModuleNotFoundError) as exc:
            missing = getattr(exc, "name", None) or "未知依赖"
            raise RagMissingDependencyError(
                f"RAG 后端 {normalized} 缺少运行时依赖: {missing}"
            ) from exc
        except RagError:
            raise
        except Exception as exc:
            raise RagConfigurationError(
                f"创建 RAG 后端 {normalized} 失败: {type(exc).__name__}"
            ) from exc

        actual_id = backend.capabilities.backend_id
        if actual_id != normalized:
            raise RagConfigurationError(
                f"RAG 后端 {normalized} 的能力声明 backend_id 不一致: {actual_id}"
            )
        return backend
