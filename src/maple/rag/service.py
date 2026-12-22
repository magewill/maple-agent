from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TypeVar

from maple.llm.tracing import trace

from .backend import RagBackend
from .config import RagSettings, load_rag_settings
from .contracts import (
    BackendCapabilities,
    BatchWriteReport,
    CollectionInfo,
    DeleteResult,
    DocumentRecord,
    MetadataFilter,
    RetrievalMode,
    RetrievalRequest,
    RetrievalResult,
)
from .embedding import Embedder
from .errors import (
    RagBackendError,
    RagDimensionMismatchError,
    RagEmbeddingError,
    RagError,
    RagValidationError,
)
from .factory import create_backend
from .fusion import reciprocal_rank_fusion
from .negotiation import (
    ensure_filter_delete_supported,
    ensure_filter_supported,
    resolve_retrieval_plan,
)
from .registry import BackendRegistry

T = TypeVar("T")


class RagService:
    """调用方访问 RAG 检索能力的统一入口。"""

    def __init__(
        self,
        backend: RagBackend,
        embedder: Embedder | None = None,
        *,
        embedding_dimension: int | None = None,
    ) -> None:
        self._backend = backend
        self._embedder = embedder
        self._embedding_dimension = embedding_dimension

    @classmethod
    def from_settings(
        cls,
        settings: RagSettings | None = None,
        embedder: Embedder | None = None,
        registry: BackendRegistry | None = None,
    ) -> RagService:
        """按环境变量/显式配置装配服务。"""
        resolved = settings or load_rag_settings()
        backend = create_backend(resolved, registry=registry)
        return cls(
            backend=backend,
            embedder=embedder,
            embedding_dimension=resolved.embedding_dimension,
        )

    @property
    def capabilities(self) -> BackendCapabilities:
        """已选后端的能力声明。"""
        return self._backend.capabilities

    @staticmethod
    def _require_collection_name(collection: str) -> None:
        if not collection.strip():
            raise RagValidationError("集合名称不能为空")

    @staticmethod
    def _call_backend(operation: str, action: Callable[[], T]) -> T:
        try:
            return action()
        except RagError:
            raise
        except Exception as exc:
            raise RagBackendError(
                f"RAG 后端 {operation} 操作失败: {type(exc).__name__}"
            ) from exc

    def _validate_vector_dimension(
        self, values: list[float], label: str
    ) -> list[float]:
        if self._embedding_dimension is not None and len(values) != self._embedding_dimension:
            raise RagDimensionMismatchError(
                f"{label}维度 {len(values)} 与配置维度 "
                f"{self._embedding_dimension} 不一致"
            )
        return values

    def _validate_explicit_vector(
        self, vector: Sequence[float], label: str
    ) -> list[float]:
        try:
            values = [float(item) for item in vector]
        except (TypeError, ValueError) as exc:
            raise RagValidationError(f"{label}不是有效的浮点向量") from exc
        if not values:
            raise RagValidationError(f"{label}不能为空向量")
        if any(not math.isfinite(item) for item in values):
            raise RagValidationError(f"{label}包含非有限值")
        return self._validate_vector_dimension(values, label)

    def _validate_embedding_vector(
        self, vector: Sequence[float], label: str
    ) -> list[float]:
        try:
            values = [float(item) for item in vector]
        except (TypeError, ValueError) as exc:
            raise RagEmbeddingError(f"{label}嵌入结果不是有效的浮点向量") from exc
        if not values:
            raise RagEmbeddingError(f"{label}嵌入结果为空向量")
        if any(not math.isfinite(item) for item in values):
            raise RagEmbeddingError(f"{label}嵌入结果包含非有限值")
        return self._validate_vector_dimension(values, label)

    def _embed_query(self, text: str) -> list[float]:
        if self._embedder is None:
            raise RagValidationError("未配置嵌入器，无法生成查询向量")
        try:
            raw = self._embedder.embed_query(text)
        except RagError:
            raise
        except Exception as exc:
            raise RagEmbeddingError(
                f"查询嵌入生成失败: {type(exc).__name__}"
            ) from exc
        return self._validate_embedding_vector(raw, "查询嵌入")

    def _embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self._embedder is None:
            raise RagValidationError("未配置嵌入器，无法生成文档向量")
        try:
            raw = self._embedder.embed_documents(texts)
        except RagError:
            raise
        except Exception as exc:
            raise RagEmbeddingError(
                f"文档嵌入生成失败: {type(exc).__name__}"
            ) from exc
        try:
            raw_vectors = list(raw)
        except TypeError as exc:
            raise RagEmbeddingError("文档嵌入结果不是向量列表") from exc
        if len(raw_vectors) != len(texts):
            raise RagEmbeddingError(
                f"文档嵌入返回数量 {len(raw_vectors)} 与输入数量 "
                f"{len(texts)} 不一致"
            )
        return [
            self._validate_embedding_vector(vector, "文档嵌入")
            for vector in raw_vectors
        ]

    def _prepare_documents(
        self,
        documents: list[DocumentRecord],
        capabilities: BackendCapabilities,
    ) -> list[DocumentRecord]:
        missing_indexes = [
            index
            for index, document in enumerate(documents)
            if document.vector is None
        ]
        computed: dict[int, list[float]] = {}
        if missing_indexes:
            if self._embedder is not None:
                texts = [documents[index].content for index in missing_indexes]
                vectors = self._embed_documents(texts)
                computed = dict(
                    zip(missing_indexes, vectors, strict=True)
                )
            elif not capabilities.supports_server_embedding:
                first_missing = documents[missing_indexes[0]]
                raise RagValidationError(
                    f"文档 {first_missing.id} 缺少向量，且未配置嵌入器或后端"
                    "不支持服务端嵌入"
                )

        prepared: list[DocumentRecord] = []
        for index, document in enumerate(documents):
            if document.vector is not None:
                values = self._validate_explicit_vector(
                    document.vector, f"文档 {document.id} 向量"
                )
                prepared.append(document.model_copy(update={"vector": values}))
            elif index in computed:
                prepared.append(
                    document.model_copy(update={"vector": computed[index]})
                )
            else:
                prepared.append(document)
        return prepared

    def _prepare_retrieval_request(
        self,
        request: RetrievalRequest,
        capabilities: BackendCapabilities,
        *,
        mode: RetrievalMode,
    ) -> RetrievalRequest:
        if mode is RetrievalMode.KEYWORD:
            if request.query is None:
                raise RagValidationError("关键词检索必须提供查询文本")
            return request.model_copy(
                update={"mode": mode, "query_vector": None}
            )

        if request.query_vector is not None:
            values = self._validate_explicit_vector(
                request.query_vector, "查询向量"
            )
            return request.model_copy(
                update={"mode": mode, "query_vector": values}
            )

        if self._embedder is not None:
            if request.query is None:
                raise RagValidationError(
                    "向量检索缺少查询文本，无法通过嵌入器生成查询向量"
                )
            vector = self._embed_query(request.query)
            return request.model_copy(
                update={"mode": mode, "query_vector": vector}
            )

        if capabilities.supports_server_embedding and request.query is not None:
            return request.model_copy(
                update={"mode": mode, "query_vector": None}
            )

        raise RagValidationError(
            "向量检索需要提供 query_vector、配置嵌入器，"
            "或选择支持服务端嵌入的后端"
        )

    def ensure_collection(
        self, collection: str, dimension: int | None = None
    ) -> CollectionInfo:
        """幂等创建或获取集合。"""
        self._require_collection_name(collection)
        effective_dimension = (
            dimension if dimension is not None else self._embedding_dimension
        )
        if effective_dimension is not None and effective_dimension < 1:
            raise RagValidationError("集合维度必须为正整数")

        capabilities = self._backend.capabilities
        with trace(
            "rag.ensure_collection",
            input={
                "backend_id": capabilities.backend_id,
                "collection": collection,
                "dimension": effective_dimension,
            },
        ) as observation:
            info = self._call_backend(
                "ensure_collection",
                lambda: self._backend.ensure_collection(
                    collection, effective_dimension
                ),
            )
            if observation is not None:
                _ = observation.update(
                    output={
                        "name": info.name,
                        "dimension": info.dimension,
                        "document_count": info.document_count,
                    }
                )
        return info

    def get_collection(self, collection: str) -> CollectionInfo:
        """获取集合信息。"""
        self._require_collection_name(collection)
        capabilities = self._backend.capabilities
        with trace(
            "rag.get_collection",
            input={
                "backend_id": capabilities.backend_id,
                "collection": collection,
            },
        ) as observation:
            info = self._call_backend(
                "get_collection",
                lambda: self._backend.get_collection(collection),
            )
            if observation is not None:
                _ = observation.update(
                    output={
                        "name": info.name,
                        "dimension": info.dimension,
                        "document_count": info.document_count,
                    }
                )
        return info

    def list_collections(self) -> list[CollectionInfo]:
        """按名称升序返回集合列表。"""
        capabilities = self._backend.capabilities
        with trace(
            "rag.list_collections",
            input={"backend_id": capabilities.backend_id},
        ) as observation:
            infos = self._call_backend(
                "list_collections", self._backend.list_collections
            )
            ordered = sorted(infos, key=lambda info: info.name)
            if observation is not None:
                _ = observation.update(output={"count": len(ordered)})
        return ordered

    def delete_collection(self, collection: str) -> None:
        """删除集合；不存在时幂等成功。"""
        self._require_collection_name(collection)
        capabilities = self._backend.capabilities
        with trace(
            "rag.delete_collection",
            input={
                "backend_id": capabilities.backend_id,
                "collection": collection,
            },
        ) as observation:
            _ = self._call_backend(
                "delete_collection",
                lambda: self._backend.delete_collection(collection),
            )
            if observation is not None:
                _ = observation.update(output={"deleted": True})

    def upsert(
        self, collection: str, documents: Sequence[DocumentRecord]
    ) -> BatchWriteReport:
        """批量幂等写入文档分块，返回逐项结果。"""
        self._require_collection_name(collection)
        docs = list(documents)
        if not docs:
            raise RagValidationError("写入文档列表不能为空")

        capabilities = self._backend.capabilities
        if (
            capabilities.max_batch_size is not None
            and len(docs) > capabilities.max_batch_size
        ):
            raise RagValidationError(
                f"批量写入数量 {len(docs)} 超过后端上限 "
                f"{capabilities.max_batch_size}"
            )

        with trace(
            "rag.upsert",
            input={
                "backend_id": capabilities.backend_id,
                "collection": collection,
                "document_count": len(docs),
            },
        ) as observation:
            prepared = self._prepare_documents(docs, capabilities)
            report = self._call_backend(
                "upsert",
                lambda: self._backend.upsert(collection, prepared),
            )
            if observation is not None:
                _ = observation.update(
                    output={
                        "succeeded": len(report.succeeded),
                        "failed": len(report.failed),
                    }
                )
        return report

    def delete(
        self,
        collection: str,
        *,
        ids: Sequence[str] | None = None,
        filter: MetadataFilter | None = None,
    ) -> DeleteResult:
        """按 ID 或过滤条件删除文档分块。"""
        self._require_collection_name(collection)
        if (ids is None) == (filter is None):
            raise RagValidationError("删除必须且只能提供 ids 或 filter 之一")

        capabilities = self._backend.capabilities
        resolved_ids: list[str] | None = None
        if ids is not None:
            resolved_ids = list(ids)
            if not resolved_ids:
                raise RagValidationError("按 ID 删除时 ids 不能为空")
            if any(not item.strip() for item in resolved_ids):
                raise RagValidationError("删除的文档 ID 不能为空白")

        with trace(
            "rag.delete",
            input={
                "backend_id": capabilities.backend_id,
                "collection": collection,
                "id_count": len(resolved_ids) if resolved_ids is not None else 0,
                "filter_condition_count": (
                    len(filter.conditions) if filter is not None else 0
                ),
                "filter_delete": filter is not None,
            },
        ) as observation:
            if filter is not None:
                ensure_filter_delete_supported(capabilities)
                ensure_filter_supported(capabilities, filter)
                result = self._call_backend(
                    "delete",
                    lambda: self._backend.delete(collection, filter=filter),
                )
            else:
                if resolved_ids is None:
                    raise RagValidationError("按 ID 删除时 ids 不能为空")
                delete_ids = resolved_ids
                result = self._call_backend(
                    "delete",
                    lambda: self._backend.delete(collection, ids=delete_ids),
                )
            if observation is not None:
                _ = observation.update(
                    output={
                        "requested_count": len(result.requested_ids),
                        "deleted_count": result.deleted_count,
                    }
                )
        return result

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        """执行检索并返回带能力协商信息的排序结果。"""
        self._require_collection_name(request.collection)
        capabilities = self._backend.capabilities

        with trace(
            "rag.retrieve",
            input={
                "backend_id": capabilities.backend_id,
                "collection": request.collection,
                "mode": request.mode.value,
                "top_k": request.top_k,
                "allow_degradation": request.allow_degradation,
                "has_filter": request.filter is not None,
                "filter_condition_count": (
                    len(request.filter.conditions)
                    if request.filter is not None
                    else 0
                ),
            },
        ) as observation:
            ensure_filter_supported(capabilities, request.filter)
            plan = resolve_retrieval_plan(capabilities, request)

            if plan.execution == "native":
                prepared = self._prepare_retrieval_request(
                    request, capabilities, mode=plan.executed_mode
                )
                items = self._call_backend(
                    "retrieve",
                    lambda: self._backend.retrieve(prepared),
                )
            else:
                vector_request = self._prepare_retrieval_request(
                    request.model_copy(
                        update={
                            "mode": RetrievalMode.VECTOR,
                            "allow_degradation": False,
                            "min_score": None,
                        }
                    ),
                    capabilities,
                    mode=RetrievalMode.VECTOR,
                )
                keyword_request = request.model_copy(
                    update={
                        "mode": RetrievalMode.KEYWORD,
                        "allow_degradation": False,
                        "min_score": None,
                        "query_vector": None,
                    }
                )
                vector_items = self._call_backend(
                    "retrieve",
                    lambda: self._backend.retrieve(vector_request),
                )
                keyword_items = self._call_backend(
                    "retrieve",
                    lambda: self._backend.retrieve(keyword_request),
                )
                items = reciprocal_rank_fusion(
                    vector_items,
                    keyword_items,
                    top_k=request.top_k,
                    min_score=request.min_score,
                )

            result = RetrievalResult(
                collection=request.collection,
                requested_mode=request.mode,
                executed_mode=plan.executed_mode,
                degraded=plan.degraded,
                degradation_reason=plan.degradation_reason,
                items=items,
            )
            if observation is not None:
                _ = observation.update(
                    output={
                        "requested_mode": result.requested_mode.value,
                        "executed_mode": result.executed_mode.value,
                        "degraded": result.degraded,
                        "item_count": len(result.items),
                        "degradation_reason": result.degradation_reason,
                    }
                )
        return result
