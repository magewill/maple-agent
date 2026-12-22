"""Maple RAG 检索能力包的精选公开入口。

主入口（检索服务、后端契约、配置、注册表与工厂）在此聚合；
错误类型、一致性检查细节与后端实现请从各自所属子模块导入。
"""

from .backend import RagBackend
from .config import RagSettings, load_env, load_rag_settings
from .contracts import (
    BackendCapabilities,
    DocumentRecord,
    RetrievalRequest,
    RetrievalResult,
    RetrievedDocument,
)
from .factory import create_backend
from .registry import BackendRegistry
from .service import RagService

__all__ = [
    "BackendCapabilities",
    "BackendRegistry",
    "DocumentRecord",
    "RagBackend",
    "RagService",
    "RagSettings",
    "RetrievalRequest",
    "RetrievalResult",
    "RetrievedDocument",
    "create_backend",
    "load_env",
    "load_rag_settings",
]
