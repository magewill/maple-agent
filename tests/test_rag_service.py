from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import pytest

from maple.rag import service as service_module
from maple.rag.backends.memory import MemoryRagBackend
from maple.rag.contracts import (
    BackendCapabilities,
    BatchWriteFailure,
    BatchWriteReport,
    CollectionInfo,
    DeleteResult,
    DocumentRecord,
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    RetrievalMode,
    RetrievalRequest,
    RetrievedDocument,
)
from maple.rag.errors import (
    ErrorCategory,
    RagBackendError,
    RagCollectionNotFoundError,
    RagConnectionError,
    RagDimensionMismatchError,
    RagEmbeddingError,
    RagError,
    RagUnsupportedCapabilityError,
    RagValidationError,
)
from maple.rag.service import RagService

_VECTOR = [1.0, 0.0, 0.0, 0.0]


def _doc(
    doc_id: str,
    content: str,
    *,
    vector: list[float] | None = None,
    metadata: dict[str, str | int | float | bool] | None = None,
) -> DocumentRecord:
    return DocumentRecord(
        id=doc_id, content=content, metadata=metadata or {}, vector=vector
    )


class _StubBackend(MemoryRagBackend):
    def __init__(
        self,
        *,
        capability_overrides: dict[str, object] | None = None,
        failures: dict[str, BaseException] | None = None,
    ) -> None:
        super().__init__(default_dimension=4)
        if capability_overrides:
            self._capabilities = self._capabilities.model_copy(
                update=capability_overrides
            )
        self._failures = failures or {}
        self.calls: list[str] = []

    def _record(self, operation: str) -> None:
        self.calls.append(operation)
        if operation in self._failures:
            raise self._failures[operation]

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._capabilities

    def ensure_collection(
        self, collection: str, dimension: int | None = None
    ) -> CollectionInfo:
        self._record("ensure_collection")
        return super().ensure_collection(collection, dimension)

    def get_collection(self, collection: str) -> CollectionInfo:
        self._record("get_collection")
        return super().get_collection(collection)

    def list_collections(self) -> list[CollectionInfo]:
        self._record("list_collections")
        return super().list_collections()

    def delete_collection(self, collection: str) -> None:
        self._record("delete_collection")
        super().delete_collection(collection)

    def upsert(
        self, collection: str, documents: Sequence[DocumentRecord]
    ) -> BatchWriteReport:
        self._record("upsert")
        return super().upsert(collection, documents)

    def delete(
        self,
        collection: str,
        *,
        ids: Sequence[str] | None = None,
        filter: MetadataFilter | None = None,
    ) -> DeleteResult:
        self._record("delete")
        return super().delete(collection, ids=ids, filter=filter)

    def retrieve(self, request: RetrievalRequest) -> list[RetrievedDocument]:
        self._record("retrieve")
        return super().retrieve(request)


class _PartialReportBackend(_StubBackend):
    def upsert(
        self, collection: str, documents: Sequence[DocumentRecord]
    ) -> BatchWriteReport:
        self._record("upsert")
        return BatchWriteReport(
            collection=collection,
            succeeded=["ok"],
            failed=[
                BatchWriteFailure(
                    id="bad",
                    category=ErrorCategory.VALIDATION,
                    message="内容非法",
                )
            ],
        )


class _FakeEmbedder:
    def __init__(
        self,
        *,
        query_vector: list[float] | None = None,
        document_vectors: list[list[float]] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.query_vector = query_vector or [1.0, 0.0]
        self.document_vectors = document_vectors or [
            [1.0, 0.0],
            [0.0, 1.0],
        ]
        self.error = error
        self.query_calls = 0
        self.document_calls = 0

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        if self.error is not None:
            raise self.error
        return list(self.query_vector)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.document_calls += 1
        if self.error is not None:
            raise self.error
        return [list(self.document_vectors[index]) for index in range(len(texts))]


def test_service_collection_operations_and_capabilities() -> None:
    backend = _StubBackend()
    service = RagService(backend, embedding_dimension=4)

    assert service.capabilities.backend_id == "memory"
    created = service.ensure_collection("c")
    assert created.dimension == 4
    assert service.ensure_collection("c") == created
    assert service.get_collection("c").name == "c"
    assert [item.name for item in service.list_collections()] == ["c"]
    service.delete_collection("c")
    service.delete_collection("c")
    with pytest.raises(RagCollectionNotFoundError):
        service.get_collection("c")

    with pytest.raises(RagValidationError):
        service.ensure_collection(" ")
    with pytest.raises(RagValidationError):
        service.ensure_collection("c", dimension=0)
    with pytest.raises(RagValidationError):
        service.get_collection(" ")
    with pytest.raises(RagValidationError):
        service.delete_collection(" ")


def test_service_upsert_validation_and_batch_limit() -> None:
    backend = _StubBackend(capability_overrides={"max_batch_size": 1})
    service = RagService(backend)

    with pytest.raises(RagValidationError):
        service.upsert("c", [])
    service.ensure_collection("c", dimension=4)
    with pytest.raises(RagValidationError):
        service.upsert(
            "c",
            [
                _doc("a", "alpha", vector=_VECTOR),
                _doc("b", "beta", vector=_VECTOR),
            ],
        )
    assert "upsert" not in backend.calls

    report = service.upsert("c", [_doc("a", "alpha", vector=_VECTOR)])
    assert report.succeeded == ["a"]
    assert "upsert" in backend.calls


def test_service_vector_resolution_explicit_embedder_and_server() -> None:
    backend = _StubBackend(
        capability_overrides={"supports_server_embedding": False}
    )
    embedder = _FakeEmbedder()
    service = RagService(
        backend, embedder=embedder, embedding_dimension=2
    )
    service.ensure_collection("c")

    report = service.upsert(
        "c", [_doc("a", "apple"), _doc("b", "carrot")]
    )
    assert report.succeeded == ["a", "b"]
    assert embedder.document_calls == 1

    result = service.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.VECTOR,
            query="apple",
            top_k=2,
        )
    )
    assert embedder.query_calls == 1
    assert result.items[0].id == "a"
    assert result.items[0].score == pytest.approx(1.0)

    explicit_backend = _StubBackend(
        capability_overrides={"supports_server_embedding": False}
    )
    explicit_service = RagService(explicit_backend, embedding_dimension=4)
    explicit_service.ensure_collection("c")
    explicit_report = explicit_service.upsert(
        "c", [_doc("x", "explicit", vector=_VECTOR)]
    )
    assert explicit_report.succeeded == ["x"]
    explicit_result = explicit_service.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.VECTOR,
            query_vector=_VECTOR,
            top_k=1,
        )
    )
    assert explicit_result.items[0].id == "x"
    assert explicit_result.items[0].score == pytest.approx(1.0)

    server_backend = _StubBackend()
    server_service = RagService(server_backend)
    server_service.ensure_collection("c", dimension=4)
    server_service.upsert("c", [_doc("s", "apple banana")])
    server_result = server_service.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.VECTOR,
            query="apple banana",
            top_k=1,
        )
    )
    assert server_result.items[0].id == "s"


def test_service_vector_resolution_missing_source_and_errors() -> None:
    backend = _StubBackend(
        capability_overrides={"supports_server_embedding": False}
    )
    service = RagService(backend)
    service.ensure_collection("c", dimension=4)

    with pytest.raises(RagValidationError, match="a"):
        service.upsert("c", [_doc("a", "apple")])
    with pytest.raises(RagValidationError):
        service.retrieve(
            RetrievalRequest(
                collection="c",
                mode=RetrievalMode.VECTOR,
                query="apple",
            )
        )
    with pytest.raises(RagValidationError):
        service.retrieve(
            RetrievalRequest(
                collection="c",
                mode=RetrievalMode.HYBRID,
                query="apple",
            )
        )
    assert "upsert" not in backend.calls
    assert "retrieve" not in backend.calls

    failing_service = RagService(
        _StubBackend(
            capability_overrides={"supports_server_embedding": False}
        ),
        embedder=_FakeEmbedder(error=RuntimeError("SECRET-EMBED")),
    )
    failing_service.ensure_collection("c", dimension=2)
    with pytest.raises(RagEmbeddingError) as exc_info:
        failing_service.upsert("c", [_doc("a", "apple")])
    assert "SECRET-EMBED" not in str(exc_info.value)
    assert "RuntimeError" in str(exc_info.value)
    assert exc_info.value.category is ErrorCategory.EMBEDDING

    wrong_count_service = RagService(
        _StubBackend(
            capability_overrides={"supports_server_embedding": False}
        ),
        embedder=_FakeEmbedder(document_vectors=[[1.0, 0.0]]),
    )
    wrong_count_service.ensure_collection("c", dimension=2)
    with pytest.raises(RagEmbeddingError):
        wrong_count_service.upsert(
            "c", [_doc("a", "apple"), _doc("b", "banana")]
        )

    dim_service = RagService(
        _StubBackend(
            capability_overrides={"supports_server_embedding": False}
        ),
        embedder=_FakeEmbedder(document_vectors=[[1.0, 0.0, 0.0]]),
        embedding_dimension=2,
    )
    dim_service.ensure_collection("c")
    with pytest.raises(RagDimensionMismatchError):
        dim_service.upsert("c", [_doc("a", "apple")])

    explicit_dim_service = RagService(
        _StubBackend(
            capability_overrides={"supports_server_embedding": False}
        ),
        embedding_dimension=2,
    )
    explicit_dim_service.ensure_collection("c")
    with pytest.raises(RagDimensionMismatchError):
        explicit_dim_service.upsert(
            "c", [_doc("a", "apple", vector=[1.0, 0.0, 0.0])]
        )
    with pytest.raises(RagDimensionMismatchError):
        explicit_dim_service.retrieve(
            RetrievalRequest(
                collection="c",
                mode=RetrievalMode.VECTOR,
                query_vector=[1.0, 0.0, 0.0],
            )
        )


def test_service_partial_report_and_error_wrapping() -> None:
    backend = _PartialReportBackend()
    service = RagService(backend)
    service.ensure_collection("c", dimension=4)
    report = service.upsert("c", [_doc("ok", "abc", vector=_VECTOR)])
    assert report.succeeded == ["ok"]
    assert report.partial_failure is True
    assert report.failed[0].id == "bad"

    failing = _StubBackend(
        failures={"retrieve": RuntimeError("SECRET-CONN")}
    )
    failing_service = RagService(failing)
    failing_service.ensure_collection("c", dimension=4)
    with pytest.raises(RagBackendError) as exc_info:
        failing_service.retrieve(
            RetrievalRequest(
                collection="c",
                mode=RetrievalMode.KEYWORD,
                query="needle",
            )
        )
    assert "SECRET-CONN" not in str(exc_info.value)
    assert "RuntimeError" in str(exc_info.value)
    assert exc_info.value.category is ErrorCategory.BACKEND_ERROR
    assert exc_info.value.retryable is False

    connection = _StubBackend(failures={"get_collection": RagConnectionError("down")})
    connection_service = RagService(connection)
    with pytest.raises(RagConnectionError) as conn_info:
        connection_service.get_collection("c")
    assert conn_info.value.retryable is True
    assert conn_info.value.category is ErrorCategory.CONNECTION


def test_service_delete_validation_and_paths() -> None:
    backend = _StubBackend()
    service = RagService(backend)
    service.ensure_collection("c", dimension=4)
    service.upsert(
        "c",
        [
            _doc("a", "apple", vector=_VECTOR, metadata={"tag": "fruit"}),
            _doc("b", "banana", vector=_VECTOR, metadata={"tag": "fruit"}),
            _doc("c", "carrot", vector=_VECTOR, metadata={"tag": "veg"}),
        ],
    )

    with pytest.raises(RagValidationError):
        service.delete("c")
    with pytest.raises(RagValidationError):
        service.delete(
            "c",
            ids=["a"],
            filter=MetadataFilter(
                conditions=[FilterCondition(field="tag", value="fruit")]
            ),
        )
    with pytest.raises(RagValidationError):
        service.delete("c", ids=[])
    with pytest.raises(RagValidationError):
        service.delete("c", ids=["  "])

    by_ids = service.delete("c", ids=["a", "missing"])
    assert by_ids.deleted_ids == ["a"]
    assert by_ids.deleted_count == 1

    by_filter = service.delete(
        "c",
        filter=MetadataFilter(
            conditions=[FilterCondition(field="tag", value="fruit")]
        ),
    )
    assert by_filter.deleted_ids == ["b"]
    assert by_filter.deleted_count == 1
    assert "delete" in backend.calls
    with pytest.raises(RagCollectionNotFoundError):
        service.delete("missing", ids=["x"])


def test_service_retrieve_native_shape_and_filter_delete_capability() -> None:
    backend = _StubBackend()
    service = RagService(backend)
    service.ensure_collection("c", dimension=4)
    service.upsert(
        "c",
        [
            _doc("a", "apple", vector=_VECTOR, metadata={"tag": "fruit"}),
            _doc("b", "carrot", vector=[0.0, 1.0, 0.0, 0.0], metadata={"tag": "veg"}),
        ],
    )
    result = service.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.VECTOR,
            query_vector=_VECTOR,
            top_k=5,
        )
    )
    assert result.requested_mode is RetrievalMode.VECTOR
    assert result.executed_mode is RetrievalMode.VECTOR
    assert result.degraded is False
    assert result.degradation_reason is None
    assert [item.id for item in result.items] == ["a", "b"]

    keyword = service.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.KEYWORD,
            query="carrot",
            top_k=5,
        )
    )
    assert [item.id for item in keyword.items] == ["b"]

    limited = _StubBackend(
        capability_overrides={"supports_filter_delete": False}
    )
    limited_service = RagService(limited)
    limited_service.ensure_collection("c", dimension=4)
    limited_service.upsert("c", [_doc("a", "apple", vector=_VECTOR)])
    with pytest.raises(RagUnsupportedCapabilityError):
        limited_service.delete(
            "c",
            filter=MetadataFilter(
                conditions=[FilterCondition(field="tag", value="fruit")]
            ),
        )


def test_service_tracing_metadata_is_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    records: list[dict[str, Any]] = []

    class _FakeObservation:
        def __init__(self, record: dict[str, Any]) -> None:
            self._record = record

        def update(self, **kwargs: Any) -> _FakeObservation:
            self._record["updates"].append(kwargs)
            return self

    @contextmanager
    def _fake_trace(
        name: str, input: Any = None, **kwargs: Any
    ) -> Iterator[_FakeObservation]:
        record: dict[str, Any] = {
            "name": name,
            "input": input,
            "updates": [],
            "extra": kwargs,
        }
        records.append(record)
        yield _FakeObservation(record)

    monkeypatch.setattr(service_module, "trace", _fake_trace)

    backend = MemoryRagBackend(default_dimension=4)
    service = RagService(backend)
    service.ensure_collection("c", dimension=4)
    service.upsert(
        "c",
        [
            _doc(
                "a",
                "TOP-SECRET-CONTENT",
                vector=[0.123456, 0.654321, 0.0, 0.0],
                metadata={"secret": "META-SECRET"},
            )
        ],
    )
    service.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.VECTOR,
            query="TOP-SECRET-QUERY",
            query_vector=[0.123456, 0.654321, 0.0, 0.0],
            top_k=1,
        )
    )
    service.get_collection("c")
    service.list_collections()
    service.delete("c", ids=["a"])
    service.delete_collection("c")

    names = [record["name"] for record in records]
    assert names == [
        "rag.ensure_collection",
        "rag.upsert",
        "rag.retrieve",
        "rag.get_collection",
        "rag.list_collections",
        "rag.delete",
        "rag.delete_collection",
    ]
    serialized = str(records)
    assert "TOP-SECRET-CONTENT" not in serialized
    assert "TOP-SECRET-QUERY" not in serialized
    assert "META-SECRET" not in serialized
    assert "0.123456" not in serialized

    retrieve_record = records[2]
    assert retrieve_record["input"]["mode"] == "vector"
    assert retrieve_record["updates"][0]["output"]["item_count"] == 1


def test_service_operations_work_without_langfuse_credentials() -> None:
    service = RagService(MemoryRagBackend(default_dimension=4))
    service.ensure_collection("c", dimension=4)
    service.upsert("c", [_doc("a", "apple", vector=_VECTOR)])
    result = service.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.VECTOR,
            query_vector=_VECTOR,
            top_k=1,
        )
    )
    assert result.items[0].id == "a"
