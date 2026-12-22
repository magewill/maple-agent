from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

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
    RetrievalPlan,
    RetrievalRequest,
    RetrievalResult,
    RetrievedDocument,
)
from maple.rag.errors import (
    ErrorCategory,
    RagBackendError,
    RagCollectionNotFoundError,
    RagConfigurationError,
    RagConnectionError,
    RagDimensionMismatchError,
    RagEmbeddingError,
    RagError,
    RagMissingDependencyError,
    RagTimeoutError,
    RagUnsupportedCapabilityError,
    RagValidationError,
)


def _capabilities(**overrides: object) -> BackendCapabilities:
    data: dict[str, object] = {
        "backend_id": "memory",
        "supported_modes": frozenset(RetrievalMode),
        "supported_filter_operators": frozenset({FilterOperator.EQ}),
    }
    data.update(overrides)
    return BackendCapabilities.model_validate(data)


def test_error_category_and_hierarchy_defaults() -> None:
    expected = {
        "configuration",
        "missing_dependency",
        "connection",
        "timeout",
        "validation",
        "unsupported_capability",
        "collection_not_found",
        "dimension_mismatch",
        "embedding",
        "backend_error",
        "partial_failure",
    }
    assert {item.value for item in ErrorCategory} == expected

    cases: list[tuple[type[RagError], ErrorCategory, bool]] = [
        (RagConfigurationError, ErrorCategory.CONFIGURATION, False),
        (RagMissingDependencyError, ErrorCategory.MISSING_DEPENDENCY, False),
        (RagConnectionError, ErrorCategory.CONNECTION, True),
        (RagTimeoutError, ErrorCategory.TIMEOUT, True),
        (RagValidationError, ErrorCategory.VALIDATION, False),
        (
            RagUnsupportedCapabilityError,
            ErrorCategory.UNSUPPORTED_CAPABILITY,
            False,
        ),
        (
            RagCollectionNotFoundError,
            ErrorCategory.COLLECTION_NOT_FOUND,
            False,
        ),
        (RagDimensionMismatchError, ErrorCategory.DIMENSION_MISMATCH, False),
        (RagEmbeddingError, ErrorCategory.EMBEDDING, False),
        (RagBackendError, ErrorCategory.BACKEND_ERROR, False),
    ]
    for error_type, category, retryable in cases:
        instance = error_type("失败")
        assert instance.category is category
        assert instance.retryable is retryable
        assert instance.message == "失败"
        assert str(instance) == "失败"


def test_backend_capabilities_validation() -> None:
    caps = _capabilities(backend_id=" Memory ")
    assert caps.backend_id == "memory"
    assert caps.supports_server_embedding is False
    assert caps.supports_filter_delete is False
    assert caps.max_batch_size is None

    with pytest.raises(ValidationError):
        _capabilities(supported_modes=frozenset())
    with pytest.raises(ValidationError):
        _capabilities(supported_filter_operators=frozenset())
    with pytest.raises(ValidationError):
        _capabilities(
            supported_filter_operators=frozenset({FilterOperator.IN})
        )
    with pytest.raises(ValidationError):
        _capabilities(max_batch_size=0)
    with pytest.raises(ValidationError):
        caps.backend_id = "other"  # type: ignore[misc]


def test_collection_info_and_document_record_validation() -> None:
    info = CollectionInfo(name="c", dimension=4, document_count=0)
    assert info.name == "c"

    with pytest.raises(ValidationError):
        CollectionInfo(name="  ")
    with pytest.raises(ValidationError):
        CollectionInfo(name="c", dimension=0)
    with pytest.raises(ValidationError):
        CollectionInfo(name="c", document_count=-1)

    record = DocumentRecord(
        id="a",
        content="hello",
        metadata={"source": "test", "rank": 1, "ok": True},
        vector=[1.0, 0.0],
    )
    assert record.vector == [1.0, 0.0]

    with pytest.raises(ValidationError):
        DocumentRecord(id=" ", content="hello")
    with pytest.raises(ValidationError):
        DocumentRecord(id="a", content="\t")
    with pytest.raises(ValidationError):
        DocumentRecord(id="a", content="hello", vector=[])
    with pytest.raises(ValidationError):
        DocumentRecord(id="a", content="hello", vector=[math.nan])
    with pytest.raises(ValidationError):
        DocumentRecord(id="a", content="hello", vector=[math.inf])
    with pytest.raises(ValidationError):
        DocumentRecord(id="a", content="hello", metadata={"bad": {"x": 1}})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        record.id = "b"  # type: ignore[misc]


def test_filter_condition_and_metadata_filter_validation() -> None:
    eq = FilterCondition(field="tag", value="fruit")
    assert eq.operator is FilterOperator.EQ
    in_cond = FilterCondition(
        field="tag", operator=FilterOperator.IN, value=["fruit", "veg"]
    )
    metadata_filter = MetadataFilter(conditions=[eq, in_cond])
    assert metadata_filter.operators == frozenset(
        {FilterOperator.EQ, FilterOperator.IN}
    )

    with pytest.raises(ValidationError):
        FilterCondition(field=" ", value="x")
    with pytest.raises(ValidationError):
        FilterCondition(field="tag", operator=FilterOperator.IN, value="x")
    with pytest.raises(ValidationError):
        FilterCondition(field="tag", operator=FilterOperator.IN, value=[])
    with pytest.raises(ValidationError):
        FilterCondition(field="tag", operator=FilterOperator.EQ, value=["x"])
    with pytest.raises(ValidationError):
        MetadataFilter(conditions=[])
    with pytest.raises(ValidationError):
        eq.value = "other"  # type: ignore[misc]


def test_retrieval_request_validation() -> None:
    vector_request = RetrievalRequest(
        collection="c", query_vector=[1.0, 0.0], top_k=3, min_score=0.2
    )
    assert vector_request.mode is RetrievalMode.VECTOR
    assert vector_request.allow_degradation is False

    text_vector_request = RetrievalRequest(collection="c", query="hello")
    assert text_vector_request.query_vector is None

    keyword_request = RetrievalRequest(
        collection="c", mode=RetrievalMode.KEYWORD, query="hello"
    )
    assert keyword_request.query == "hello"

    hybrid_request = RetrievalRequest(
        collection="c",
        mode=RetrievalMode.HYBRID,
        query="hello",
        query_vector=[1.0],
        allow_degradation=True,
    )
    assert hybrid_request.allow_degradation is True

    with pytest.raises(ValidationError):
        RetrievalRequest(collection=" ", query_vector=[1.0])
    with pytest.raises(ValidationError):
        RetrievalRequest(collection="c")
    with pytest.raises(ValidationError):
        RetrievalRequest(collection="c", mode=RetrievalMode.KEYWORD)
    with pytest.raises(ValidationError):
        RetrievalRequest(collection="c", mode=RetrievalMode.HYBRID)
    with pytest.raises(ValidationError):
        RetrievalRequest(collection="c", query="   ")
    with pytest.raises(ValidationError):
        RetrievalRequest(collection="c", query="x", top_k=0)
    with pytest.raises(ValidationError):
        RetrievalRequest(collection="c", query="x", top_k=101)
    with pytest.raises(ValidationError):
        RetrievalRequest(collection="c", query="x", min_score=-0.1)
    with pytest.raises(ValidationError):
        RetrievalRequest(collection="c", query="x", min_score=1.1)
    with pytest.raises(ValidationError):
        RetrievalRequest(collection="c", query_vector=[])
    with pytest.raises(ValidationError):
        RetrievalRequest(collection="c", query_vector=[math.nan])
    with pytest.raises(ValidationError):
        vector_request.mode = RetrievalMode.KEYWORD  # type: ignore[misc]


def test_retrieved_document_and_result_invariants() -> None:
    item = RetrievedDocument(
        id="a", content="hello", score=0.5, metadata={"source": "x"}
    )
    assert item.score == 0.5

    with pytest.raises(ValidationError):
        RetrievedDocument(id=" ", content="hello", score=0.1)
    with pytest.raises(ValidationError):
        RetrievedDocument(id="a", content=" ", score=0.1)
    with pytest.raises(ValidationError):
        RetrievedDocument(id="a", content="hello", score=-0.1)
    with pytest.raises(ValidationError):
        RetrievedDocument(id="a", content="hello", score=1.1)

    native = RetrievalResult(
        collection="c",
        requested_mode=RetrievalMode.VECTOR,
        executed_mode=RetrievalMode.VECTOR,
        items=[item],
    )
    assert native.degraded is False

    degraded = RetrievalResult(
        collection="c",
        requested_mode=RetrievalMode.HYBRID,
        executed_mode=RetrievalMode.HYBRID,
        degraded=True,
        degradation_reason="fallback",
        items=[item],
    )
    assert degraded.degraded is True

    with pytest.raises(ValidationError):
        RetrievalResult(
            collection="c",
            requested_mode=RetrievalMode.VECTOR,
            executed_mode=RetrievalMode.KEYWORD,
        )
    with pytest.raises(ValidationError):
        RetrievalResult(
            collection="c",
            requested_mode=RetrievalMode.HYBRID,
            executed_mode=RetrievalMode.HYBRID,
            degraded=True,
        )
    with pytest.raises(ValidationError):
        RetrievalResult(
            collection="c",
            requested_mode=RetrievalMode.VECTOR,
            executed_mode=RetrievalMode.VECTOR,
            degraded=False,
            degradation_reason="should not exist",
        )


def test_batch_write_report_and_delete_result_validation() -> None:
    ok = BatchWriteReport(collection="c", succeeded=["a", "b"])
    assert ok.has_failures is False
    assert ok.partial_failure is False

    failure = BatchWriteFailure(
        id="b", category=ErrorCategory.DIMENSION_MISMATCH, message="维度不一致"
    )
    partial = BatchWriteReport(collection="c", succeeded=["a"], failed=[failure])
    assert partial.has_failures is True
    assert partial.partial_failure is True

    all_failed = BatchWriteReport(collection="c", failed=[failure])
    assert all_failed.partial_failure is False

    with pytest.raises(ValidationError):
        BatchWriteReport(collection="c", succeeded=["a", "a"])
    with pytest.raises(ValidationError):
        BatchWriteReport(
            collection="c",
            succeeded=["a"],
            failed=[BatchWriteFailure(id="a", category=ErrorCategory.VALIDATION, message="x")],
        )
    with pytest.raises(ValidationError):
        BatchWriteReport(collection="c", succeeded=[" "])
    with pytest.raises(ValidationError):
        BatchWriteFailure(id="a", category=ErrorCategory.VALIDATION, message=" ")

    delete_ok = DeleteResult(
        collection="c",
        requested_ids=["a", "b"],
        deleted_ids=["a"],
        deleted_count=1,
    )
    assert delete_ok.deleted_count == 1

    with pytest.raises(ValidationError):
        DeleteResult(
            collection="c",
            requested_ids=["a"],
            deleted_ids=["a", "b"],
            deleted_count=2,
        )
    with pytest.raises(ValidationError):
        DeleteResult(
            collection="c",
            requested_ids=["a", "a"],
            deleted_ids=[],
            deleted_count=0,
        )
    with pytest.raises(ValidationError):
        DeleteResult(collection="c", deleted_count=-1)


def test_retrieval_plan_validation() -> None:
    native = RetrievalPlan(
        execution="native",
        executed_mode=RetrievalMode.VECTOR,
        degraded=False,
    )
    assert native.execution == "native"

    fallback = RetrievalPlan(
        execution="fusion_fallback",
        executed_mode=RetrievalMode.HYBRID,
        degraded=True,
        degradation_reason="fallback",
    )
    assert fallback.degraded is True

    with pytest.raises(ValidationError):
        RetrievalPlan(
            execution="native",
            executed_mode=RetrievalMode.VECTOR,
            degraded=True,
            degradation_reason="x",
        )
    with pytest.raises(ValidationError):
        RetrievalPlan(
            execution="fusion_fallback",
            executed_mode=RetrievalMode.HYBRID,
            degraded=False,
        )
    with pytest.raises(ValidationError):
        RetrievalPlan(
            execution="fusion_fallback",
            executed_mode=RetrievalMode.HYBRID,
            degraded=True,
        )
