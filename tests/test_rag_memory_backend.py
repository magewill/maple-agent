from __future__ import annotations

import pytest

from maple.rag.backends.memory import MemoryRagBackend
from maple.rag.contracts import (
    DocumentRecord,
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    RetrievalMode,
    RetrievalRequest,
)
from maple.rag.errors import (
    ErrorCategory,
    RagCollectionNotFoundError,
    RagDimensionMismatchError,
    RagValidationError,
)


def _doc(
    doc_id: str,
    content: str,
    *,
    metadata: dict[str, str | int | float | bool] | None = None,
    vector: list[float] | None = None,
) -> DocumentRecord:
    return DocumentRecord(
        id=doc_id, content=content, metadata=metadata or {}, vector=vector
    )


def _setup(backend: MemoryRagBackend, collection: str = "c") -> None:
    backend.ensure_collection(collection, dimension=4)
    report = backend.upsert(
        collection,
        [
            _doc(
                "a",
                "apple banana",
                metadata={"tag": "fruit", "num": 1},
                vector=[1.0, 0.0, 0.0, 0.0],
            ),
            _doc(
                "b",
                "carrot",
                metadata={"tag": "veg", "num": 5},
                vector=[0.0, 1.0, 0.0, 0.0],
            ),
            _doc(
                "c",
                "apple pie",
                metadata={"tag": "fruit", "num": 3},
                vector=[0.8, 0.2, 0.0, 0.0],
            ),
        ],
    )
    assert not report.failed


def test_memory_backend_capabilities_and_invalid_construction() -> None:
    backend = MemoryRagBackend()
    caps = backend.capabilities
    assert caps.backend_id == "memory"
    assert caps.supported_modes == frozenset(RetrievalMode)
    assert caps.supported_filter_operators == frozenset(FilterOperator)
    assert caps.supports_server_embedding is True
    assert caps.supports_filter_delete is True
    assert caps.max_batch_size is None

    with pytest.raises(RagValidationError):
        MemoryRagBackend(default_dimension=0)


def test_memory_backend_collection_lifecycle() -> None:
    backend = MemoryRagBackend()
    created = backend.ensure_collection("z", dimension=4)
    assert created.name == "z"
    assert created.dimension == 4
    assert created.document_count == 0

    again = backend.ensure_collection("z", dimension=4)
    assert again == created

    backend.ensure_collection("a", dimension=4)
    assert [item.name for item in backend.list_collections()] == ["a", "z"]

    with pytest.raises(RagDimensionMismatchError):
        backend.ensure_collection("z", dimension=8)
    with pytest.raises(RagValidationError):
        backend.ensure_collection(" ")
    with pytest.raises(RagValidationError):
        backend.ensure_collection("bad", dimension=0)

    backend.delete_collection("z")
    backend.delete_collection("z")
    with pytest.raises(RagCollectionNotFoundError):
        backend.get_collection("z")
    with pytest.raises(RagCollectionNotFoundError):
        backend.get_collection("missing")


def test_memory_backend_upsert_idempotent_and_deep_copy() -> None:
    backend = MemoryRagBackend()
    _setup(backend)

    report = backend.upsert(
        "c",
        [
            _doc(
                "a",
                "apple updated",
                metadata={"tag": "fruit", "num": 2},
                vector=[1.0, 0.0, 0.0, 0.0],
            )
        ],
    )
    assert report.succeeded == ["a"]
    assert not report.failed
    info = backend.get_collection("c")
    assert info.document_count == 3

    result = backend.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.VECTOR,
            query_vector=[1.0, 0.0, 0.0, 0.0],
            top_k=5,
        )
    )
    item_a = [item for item in result if item.id == "a"]
    assert len(item_a) == 1
    assert item_a[0].content == "apple updated"
    item_a[0].metadata["tampered"] = True
    again = backend.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.VECTOR,
            query_vector=[1.0, 0.0, 0.0, 0.0],
            top_k=5,
        )
    )
    item_a_again = [item for item in again if item.id == "a"][0]
    assert "tampered" not in item_a_again.metadata


def test_memory_backend_retrieval_modes_and_ordering() -> None:
    backend = MemoryRagBackend()
    _setup(backend)

    vector_items = backend.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.VECTOR,
            query_vector=[1.0, 0.0, 0.0, 0.0],
            top_k=2,
        )
    )
    assert len(vector_items) == 2
    assert vector_items[0].id == "a"
    assert vector_items[0].score == pytest.approx(1.0)
    assert vector_items[1].id == "c"
    assert vector_items[1].score < vector_items[0].score

    keyword_items = backend.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.KEYWORD,
            query="apple",
            top_k=5,
        )
    )
    assert {item.id for item in keyword_items} == {"a", "c"}
    assert all(item.score == pytest.approx(1.0) for item in keyword_items)
    assert [item.id for item in keyword_items] == sorted(
        [item.id for item in keyword_items]
    )

    hybrid_items = backend.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.HYBRID,
            query="apple",
            query_vector=[1.0, 0.0, 0.0, 0.0],
            top_k=5,
        )
    )
    assert [item.id for item in hybrid_items] == ["a", "c", "b"]
    assert hybrid_items[0].score == pytest.approx(1.0)
    assert len({item.id for item in hybrid_items}) == 3

    empty = backend.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.VECTOR,
            query_vector=[0.0, 0.0, 1.0, 0.0],
            top_k=5,
            min_score=0.9,
        )
    )
    assert empty == []


def test_memory_backend_keyword_min_score_and_no_tokens() -> None:
    backend = MemoryRagBackend()
    backend.ensure_collection("c", dimension=4)
    backend.upsert(
        "c",
        [
            _doc("a", "red green blue", metadata={}, vector=[1, 0, 0, 0]),
            _doc("b", "red only", metadata={}, vector=[1, 0, 0, 0]),
        ],
    )
    items = backend.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.KEYWORD,
            query="red green blue",
            top_k=5,
            min_score=1.0,
        )
    )
    assert [item.id for item in items] == ["a"]
    assert backend.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.KEYWORD,
            query="!!!",
            top_k=5,
        )
    ) == []


def test_memory_backend_server_side_embedding_without_vectors() -> None:
    backend = MemoryRagBackend(default_dimension=64)
    backend.ensure_collection("c", dimension=8)
    report = backend.upsert(
        "c",
        [
            _doc("a", "apple banana"),
            _doc("b", "carrot"),
        ],
    )
    assert report.succeeded == ["a", "b"]
    assert backend.get_collection("c").dimension == 8

    items = backend.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.VECTOR,
            query="apple banana",
            top_k=2,
        )
    )
    assert items
    assert items[0].id == "a"
    assert items[0].score > 0.9


def test_memory_backend_metadata_filters_and_filter_delete() -> None:
    backend = MemoryRagBackend()
    _setup(backend)

    def retrieve(condition: FilterCondition, *, mode: RetrievalMode = RetrievalMode.VECTOR) -> set[str]:
        request = RetrievalRequest(
            collection="c",
            mode=mode,
            query="apple",
            query_vector=[1.0, 0.0, 0.0, 0.0],
            top_k=10,
            filter=MetadataFilter(conditions=[condition]),
        )
        return {item.id for item in backend.retrieve(request)}

    assert retrieve(FilterCondition(field="tag", value="fruit")) == {"a", "c"}
    assert retrieve(
        FilterCondition(field="num", operator=FilterOperator.GTE, value=3)
    ) == {"b", "c"}
    assert retrieve(
        FilterCondition(field="num", operator=FilterOperator.LTE, value=1)
    ) == {"a"}
    assert retrieve(
        FilterCondition(field="tag", operator=FilterOperator.IN, value=["veg"])
    ) == {"b"}
    assert retrieve(FilterCondition(field="missing", value="x")) == set()
    assert retrieve(
        FilterCondition(field="tag", value="fruit"), mode=RetrievalMode.KEYWORD
    ) == {"a", "c"}

    deleted = backend.delete(
        "c",
        filter=MetadataFilter(
            conditions=[FilterCondition(field="tag", value="fruit")]
        ),
    )
    assert deleted.deleted_count == 2
    assert deleted.requested_ids == []
    assert set(deleted.deleted_ids) == {"a", "c"}
    assert backend.get_collection("c").document_count == 1


def test_memory_backend_delete_by_ids_and_validation() -> None:
    backend = MemoryRagBackend()
    _setup(backend)

    deleted = backend.delete("c", ids=["a", "missing", "a"])
    assert deleted.requested_ids == ["a", "missing"]
    assert deleted.deleted_ids == ["a"]
    assert deleted.deleted_count == 1

    again = backend.delete("c", ids=["a", "missing"])
    assert again.deleted_ids == []
    assert again.deleted_count == 0

    with pytest.raises(RagValidationError):
        backend.delete("c")
    with pytest.raises(RagValidationError):
        backend.delete("c", ids=[])
    with pytest.raises(RagValidationError):
        backend.delete("c", ids=["  "])
    with pytest.raises(RagValidationError):
        backend.delete(
            "c",
            ids=["a"],
            filter=MetadataFilter(conditions=[FilterCondition(field="tag", value="x")]),
        )
    with pytest.raises(RagCollectionNotFoundError):
        backend.delete("missing", ids=["a"])
    with pytest.raises(RagCollectionNotFoundError):
        backend.upsert("missing", [_doc("x", "content", vector=[1, 0, 0, 0])])
    with pytest.raises(RagValidationError):
        backend.upsert("c", [])
    with pytest.raises(RagCollectionNotFoundError):
        backend.retrieve(
            RetrievalRequest(
                collection="missing",
                mode=RetrievalMode.KEYWORD,
                query="apple",
            )
        )


def test_memory_backend_partial_batch_failure_and_dimension_errors() -> None:
    backend = MemoryRagBackend(default_dimension=4)
    backend.ensure_collection("c", dimension=4)
    report = backend.upsert(
        "c",
        [
            _doc("ok", "apple banana", vector=[1.0, 0.0, 0.0, 0.0]),
            _doc("bad", "apple", vector=[1.0, 0.0]),
        ],
    )
    assert report.succeeded == ["ok"]
    assert report.partial_failure is True
    assert report.has_failures is True
    assert [failure.id for failure in report.failed] == ["bad"]
    assert report.failed[0].category is ErrorCategory.DIMENSION_MISMATCH
    assert backend.get_collection("c").document_count == 1

    with pytest.raises(RagDimensionMismatchError):
        backend.retrieve(
            RetrievalRequest(
                collection="c",
                mode=RetrievalMode.VECTOR,
                query_vector=[1.0, 0.0],
                top_k=5,
            )
        )


def test_memory_backend_collection_dimension_inferred_on_first_write() -> None:
    backend = MemoryRagBackend(default_dimension=16)
    created = backend.ensure_collection("c")
    assert created.dimension is None
    backend.upsert(
        "c",
        [_doc("a", "apple", vector=[1.0, 0.0, 0.0])],
    )
    assert backend.get_collection("c").dimension == 3

    backend2 = MemoryRagBackend(default_dimension=16)
    backend2.ensure_collection("c")
    backend2.upsert("c", [_doc("a", "apple")])
    assert backend2.get_collection("c").dimension == 16
