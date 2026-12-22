from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..contracts import (
    BackendCapabilities,
    BatchWriteFailure,
    BatchWriteReport,
    CollectionInfo,
    DeleteResult,
    DocumentRecord,
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataMap,
    MetadataScalar,
    RetrievalMode,
    RetrievalRequest,
    RetrievedDocument,
)
from ..errors import (
    RagBackendError,
    RagCollectionNotFoundError,
    RagDimensionMismatchError,
    RagError,
    RagUnsupportedCapabilityError,
    RagValidationError,
)
from ..fusion import reciprocal_rank_fusion

DEFAULT_DIMENSION = 64
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")


@dataclass
class _Collection:
    dimension: int | None
    documents: dict[str, DocumentRecord] = field(default_factory=dict)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.lower())


def _require_collection_name(collection: str) -> str:
    if not collection.strip():
        raise RagValidationError("集合名称不能为空")
    return collection


def _normalize_vector(vector: Sequence[float], dimension: int) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return [0.0] * dimension
    return [value / norm for value in vector]


def _deterministic_embedding(text: str, dimension: int) -> list[float]:
    vector = [0.0] * dimension
    tokens = _tokenize(text)
    if not tokens:
        return vector
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimension
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    return _normalize_vector(vector, dimension)


def _cosine_score(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise RagDimensionMismatchError(
            f"向量维度不一致: {len(left)} 与 {len(right)}"
        )
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    score = dot / (left_norm * right_norm)
    return max(0.0, min(1.0, score))


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _scalar_equals(actual: MetadataScalar, expected: MetadataScalar) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual is expected
    if isinstance(actual, str) or isinstance(expected, str):
        return isinstance(actual, str) and isinstance(expected, str) and actual == expected
    if _is_number(actual) and _is_number(expected):
        return float(actual) == float(expected)
    return False


def _matches_condition(metadata: MetadataMap, condition: FilterCondition) -> bool:
    if condition.field not in metadata:
        return False
    actual = metadata[condition.field]
    expected = condition.value
    if condition.operator is FilterOperator.EQ:
        return not isinstance(expected, list) and _scalar_equals(actual, expected)
    if condition.operator is FilterOperator.IN:
        if not isinstance(expected, list):
            return False
        return any(_scalar_equals(actual, item) for item in expected)
    if isinstance(expected, list):
        return False
    if not _is_number(actual) or not _is_number(expected):
        return False
    if condition.operator is FilterOperator.GTE:
        return float(actual) >= float(expected)
    if condition.operator is FilterOperator.LTE:
        return float(actual) <= float(expected)
    return False


def _matches_filter(metadata: MetadataMap, metadata_filter: MetadataFilter | None) -> bool:
    if metadata_filter is None:
        return True
    return all(
        _matches_condition(metadata, condition)
        for condition in metadata_filter.conditions
    )


class MemoryRagBackend:
    """零外部依赖的进程内参考后端，用于开发、演示与契约一致性检查。"""

    def __init__(self, default_dimension: int = DEFAULT_DIMENSION) -> None:
        if default_dimension < 1:
            raise RagValidationError("默认向量维度必须为正整数")
        self._default_dimension = default_dimension
        self._collections: dict[str, _Collection] = {}
        self._capabilities = BackendCapabilities(
            backend_id="memory",
            supported_modes=frozenset(RetrievalMode),
            supported_filter_operators=frozenset(FilterOperator),
            supports_server_embedding=True,
            supports_filter_delete=True,
            max_batch_size=None,
        )

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._capabilities

    def _get_collection(self, collection: str) -> _Collection:
        _require_collection_name(collection)
        try:
            return self._collections[collection]
        except KeyError as exc:
            raise RagCollectionNotFoundError(f"集合不存在: {collection}") from exc

    @staticmethod
    def _to_collection_info(name: str, data: _Collection) -> CollectionInfo:
        return CollectionInfo(
            name=name,
            dimension=data.dimension,
            document_count=len(data.documents),
        )

    def ensure_collection(
        self, collection: str, dimension: int | None = None
    ) -> CollectionInfo:
        _require_collection_name(collection)
        if dimension is not None and dimension < 1:
            raise RagValidationError("集合维度必须为正整数")
        existing = self._collections.get(collection)
        if existing is None:
            data = _Collection(dimension=dimension)
            self._collections[collection] = data
            return self._to_collection_info(collection, data)
        if dimension is not None:
            if existing.dimension is None:
                existing.dimension = dimension
            elif existing.dimension != dimension:
                raise RagDimensionMismatchError(
                    f"集合 {collection} 已有维度 {existing.dimension}，"
                    f"与请求维度 {dimension} 不一致"
                )
        return self._to_collection_info(collection, existing)

    def get_collection(self, collection: str) -> CollectionInfo:
        data = self._get_collection(collection)
        return self._to_collection_info(collection, data)

    def list_collections(self) -> list[CollectionInfo]:
        return [
            self._to_collection_info(name, self._collections[name])
            for name in sorted(self._collections)
        ]

    def delete_collection(self, collection: str) -> None:
        _require_collection_name(collection)
        _ = self._collections.pop(collection, None)

    def _resolve_document_vector(
        self,
        collection: str,
        data: _Collection,
        document: DocumentRecord,
    ) -> list[float]:
        if document.vector is not None:
            values = list(document.vector)
            if data.dimension is None:
                data.dimension = len(values)
            elif data.dimension != len(values):
                raise RagDimensionMismatchError(
                    f"集合 {collection} 维度为 {data.dimension}，"
                    f"文档 {document.id} 向量维度为 {len(values)}"
                )
            return values
        dimension = (
            data.dimension
            if data.dimension is not None
            else self._default_dimension
        )
        if data.dimension is None:
            data.dimension = dimension
        return _deterministic_embedding(document.content, dimension)

    def upsert(
        self, collection: str, documents: Sequence[DocumentRecord]
    ) -> BatchWriteReport:
        data = self._get_collection(collection)
        if not documents:
            raise RagValidationError("写入文档列表不能为空")

        succeeded: list[str] = []
        failed: list[BatchWriteFailure] = []

        for document in documents:
            try:
                vector = self._resolve_document_vector(
                    collection, data, document
                )
                stored = document.model_copy(update={"vector": vector})
                data.documents[document.id] = stored
                if document.id not in succeeded:
                    succeeded.append(document.id)
            except RagError as exc:
                if document.id in succeeded:
                    succeeded.remove(document.id)
                failed.append(
                    BatchWriteFailure(
                        id=document.id,
                        category=exc.category,
                        message=exc.message,
                    )
                )
            except Exception as exc:
                if document.id in succeeded:
                    succeeded.remove(document.id)
                failed.append(
                    BatchWriteFailure(
                        id=document.id,
                        category=RagBackendError.category,
                        message=f"写入文档 {document.id} 失败: {type(exc).__name__}",
                    )
                )

        return BatchWriteReport(
            collection=collection, succeeded=succeeded, failed=failed
        )

    def delete(
        self,
        collection: str,
        *,
        ids: Sequence[str] | None = None,
        filter: MetadataFilter | None = None,
    ) -> DeleteResult:
        data = self._get_collection(collection)
        if (ids is None) == (filter is None):
            raise RagValidationError("删除必须且只能提供 ids 或 filter 之一")

        if filter is not None:
            if not self._capabilities.supports_filter_delete:
                raise RagUnsupportedCapabilityError(
                    f"后端 {self._capabilities.backend_id} 不支持按过滤条件删除"
                )
            unsupported = (
                filter.operators
                - self._capabilities.supported_filter_operators
            )
            if unsupported:
                raise RagUnsupportedCapabilityError(
                    "后端不支持过滤条件包含的操作符"
                )
            matching_ids = sorted(
                document_id
                for document_id, document in data.documents.items()
                if _matches_filter(document.metadata, filter)
            )
            for document_id in matching_ids:
                del data.documents[document_id]
            return DeleteResult(
                collection=collection,
                requested_ids=[],
                deleted_ids=matching_ids,
                deleted_count=len(matching_ids),
            )

        assert ids is not None
        requested_ids: list[str] = []
        for item in ids:
            if not item.strip():
                raise RagValidationError("删除的文档 ID 不能为空白")
            if item not in requested_ids:
                requested_ids.append(item)
        if not requested_ids:
            raise RagValidationError("按 ID 删除时 ids 不能为空")
        deleted_ids: list[str] = []
        for item in requested_ids:
            if item in data.documents:
                del data.documents[item]
                deleted_ids.append(item)
        return DeleteResult(
            collection=collection,
            requested_ids=requested_ids,
            deleted_ids=deleted_ids,
            deleted_count=len(deleted_ids),
        )

    def _score_vector(
        self,
        data: _Collection,
        collection: str,
        request: RetrievalRequest,
    ) -> list[float] | None:
        if request.query_vector is not None:
            values = list(request.query_vector)
            if data.dimension is not None and len(values) != data.dimension:
                raise RagDimensionMismatchError(
                    f"集合 {collection} 维度为 {data.dimension}，"
                    f"查询向量维度为 {len(values)}"
                )
            return values
        if request.query is None:
            raise RagValidationError("向量检索需要 query_vector 或查询文本")
        dimension = (
            data.dimension
            if data.dimension is not None
            else self._default_dimension
        )
        return _deterministic_embedding(request.query, dimension)

    def _vector_channel(
        self,
        data: _Collection,
        request: RetrievalRequest,
    ) -> list[RetrievedDocument]:
        query_vector = self._score_vector(data, request.collection, request)
        if query_vector is None:
            return []
        candidates: list[RetrievedDocument] = []
        for document_id, document in data.documents.items():
            if not _matches_filter(document.metadata, request.filter):
                continue
            if document.vector is None:
                continue
            score = _cosine_score(query_vector, document.vector)
            candidates.append(
                RetrievedDocument(
                    id=document_id,
                    content=document.content,
                    score=score,
                    metadata=dict(document.metadata),
                )
            )
        candidates.sort(key=lambda item: (-item.score, item.id))
        if request.min_score is not None:
            candidates = [
                item
                for item in candidates
                if item.score >= request.min_score
            ]
        return candidates[: request.top_k]

    def _keyword_channel(
        self,
        data: _Collection,
        request: RetrievalRequest,
    ) -> list[RetrievedDocument]:
        if request.query is None:
            raise RagValidationError("关键词检索必须提供查询文本")
        query_tokens = _tokenize(request.query)
        if not query_tokens:
            return []
        query_set = set(query_tokens)
        candidates: list[RetrievedDocument] = []
        for document_id, document in data.documents.items():
            if not _matches_filter(document.metadata, request.filter):
                continue
            document_tokens = set(_tokenize(document.content))
            matched = len(query_set & document_tokens)
            if matched == 0:
                continue
            score = matched / len(query_set)
            if request.min_score is not None and score < request.min_score:
                continue
            candidates.append(
                RetrievedDocument(
                    id=document_id,
                    content=document.content,
                    score=max(0.0, min(1.0, score)),
                    metadata=dict(document.metadata),
                )
            )
        candidates.sort(key=lambda item: (-item.score, item.id))
        return candidates[: request.top_k]

    def retrieve(self, request: RetrievalRequest) -> list[RetrievedDocument]:
        data = self._get_collection(request.collection)
        if request.mode not in self._capabilities.supported_modes:
            supported = ", ".join(
                sorted(item.value for item in self._capabilities.supported_modes)
            )
            raise RagUnsupportedCapabilityError(
                f"后端不支持检索模式 {request.mode.value}；支持的模式: {supported}"
            )
        unsupported = (
            (request.filter.operators if request.filter is not None else frozenset())
            - self._capabilities.supported_filter_operators
        )
        if unsupported:
            raise RagUnsupportedCapabilityError("后端不支持过滤条件包含的操作符")

        if request.mode is RetrievalMode.VECTOR:
            return self._vector_channel(data, request)
        if request.mode is RetrievalMode.KEYWORD:
            return self._keyword_channel(data, request)

        vector_items = self._vector_channel(
            data,
            request.model_copy(update={"min_score": None}),
        )
        keyword_items = self._keyword_channel(
            data,
            request.model_copy(update={"min_score": None}),
        )
        return reciprocal_rank_fusion(
            vector_items,
            keyword_items,
            top_k=request.top_k,
            min_score=request.min_score,
        )
