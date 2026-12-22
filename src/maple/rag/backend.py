from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from .contracts import (
    BackendCapabilities,
    BatchWriteReport,
    CollectionInfo,
    DeleteResult,
    DocumentRecord,
    MetadataFilter,
    RetrievalRequest,
    RetrievedDocument,
)


class RagBackend(Protocol):
    """可插拔检索后端的统一协议。"""

    @property
    def capabilities(self) -> BackendCapabilities:
        """后端身份与能力声明。"""
        ...

    def ensure_collection(
        self, collection: str, dimension: int | None = None
    ) -> CollectionInfo:
        """幂等创建或获取集合。"""
        ...

    def get_collection(self, collection: str) -> CollectionInfo:
        """获取集合信息；不存在时抛出 RagCollectionNotFoundError。"""
        ...

    def list_collections(self) -> list[CollectionInfo]:
        """按名称升序返回所有集合信息。"""
        ...

    def delete_collection(self, collection: str) -> None:
        """删除集合；不存在时幂等成功。"""
        ...

    def upsert(
        self, collection: str, documents: Sequence[DocumentRecord]
    ) -> BatchWriteReport:
        """按集合内文档 ID 覆盖写入分块，返回逐项结果。"""
        ...

    def delete(
        self,
        collection: str,
        *,
        ids: Sequence[str] | None = None,
        filter: MetadataFilter | None = None,
    ) -> DeleteResult:
        """按 ID 或过滤条件删除分块；不存在的 ID 幂等忽略。"""
        ...

    def retrieve(self, request: RetrievalRequest) -> list[RetrievedDocument]:
        """执行指定模式的检索并返回排序后的结果。"""
        ...
