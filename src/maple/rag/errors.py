from __future__ import annotations

from enum import StrEnum
from typing import override


class ErrorCategory(StrEnum):
    """RAG 操作的错误类别。"""

    CONFIGURATION = "configuration"
    MISSING_DEPENDENCY = "missing_dependency"
    CONNECTION = "connection"
    TIMEOUT = "timeout"
    VALIDATION = "validation"
    UNSUPPORTED_CAPABILITY = "unsupported_capability"
    COLLECTION_NOT_FOUND = "collection_not_found"
    DIMENSION_MISMATCH = "dimension_mismatch"
    EMBEDDING = "embedding"
    BACKEND_ERROR = "backend_error"
    PARTIAL_FAILURE = "partial_failure"


class RagError(Exception):
    """RAG 领域错误基类；消息不得包含密钥等敏感信息。"""

    category: ErrorCategory = ErrorCategory.BACKEND_ERROR
    default_retryable: bool = False

    def __init__(self, message: str, *, retryable: bool | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = (
            self.default_retryable if retryable is None else retryable
        )

    @override
    def __str__(self) -> str:
        return self.message


class RagConfigurationError(RagError):
    """配置缺失、非法或后端注册/能力声明不一致。"""

    category = ErrorCategory.CONFIGURATION
    default_retryable = False


class RagMissingDependencyError(RagError):
    """已选后端缺少运行时依赖。"""

    category = ErrorCategory.MISSING_DEPENDENCY
    default_retryable = False


class RagConnectionError(RagError):
    """外部检索服务不可达。"""

    category = ErrorCategory.CONNECTION
    default_retryable = True


class RagTimeoutError(RagError):
    """检索后端操作超时。"""

    category = ErrorCategory.TIMEOUT
    default_retryable = True


class RagValidationError(RagError):
    """请求或参数校验失败。"""

    category = ErrorCategory.VALIDATION
    default_retryable = False


class RagUnsupportedCapabilityError(RagError):
    """请求的模式、过滤或删除能力不受后端支持。"""

    category = ErrorCategory.UNSUPPORTED_CAPABILITY
    default_retryable = False


class RagCollectionNotFoundError(RagError):
    """操作目标集合不存在。"""

    category = ErrorCategory.COLLECTION_NOT_FOUND
    default_retryable = False


class RagDimensionMismatchError(RagError):
    """向量维度与集合或配置维度不一致。"""

    category = ErrorCategory.DIMENSION_MISMATCH
    default_retryable = False


class RagEmbeddingError(RagError):
    """嵌入向量生成失败。"""

    category = ErrorCategory.EMBEDDING
    default_retryable = False


class RagBackendError(RagError):
    """未归类的后端失败兜底错误。"""

    category = ErrorCategory.BACKEND_ERROR
    default_retryable = False
