from __future__ import annotations

import pytest

from maple.rag.backends.memory import MemoryRagBackend
from maple.rag.contracts import (
    BackendCapabilities,
    DocumentRecord,
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    RetrievalMode,
    RetrievalRequest,
    RetrievedDocument,
)
from maple.rag.errors import RagUnsupportedCapabilityError
from maple.rag.negotiation import (
    ensure_filter_delete_supported,
    ensure_filter_supported,
    resolve_retrieval_plan,
)
from maple.rag.service import RagService

_VECTOR = [1.0, 0.0, 0.0, 0.0]


def _capabilities(**overrides: object) -> BackendCapabilities:
    data: dict[str, object] = {
        "backend_id": "memory",
        "supported_modes": frozenset(
            {RetrievalMode.VECTOR, RetrievalMode.KEYWORD}
        ),
        "supported_filter_operators": frozenset({FilterOperator.EQ}),
    }
    data.update(overrides)
    return BackendCapabilities.model_validate(data)


class _CapsBackend(MemoryRagBackend):
    def __init__(self, **overrides: object) -> None:
        super().__init__(default_dimension=4)
        self._capabilities = self._capabilities.model_copy(update=overrides)
        self.retrieve_calls = 0

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._capabilities

    def retrieve(self, request: RetrievalRequest) -> list[RetrievedDocument]:
        self.retrieve_calls += 1
        return super().retrieve(request)


def _doc(
    doc_id: str,
    content: str,
    *,
    vector: list[float] | None = None,
    metadata: dict[str, str | int | float | bool] | None = None,
) -> DocumentRecord:
    return DocumentRecord(
        id=doc_id,
        content=content,
        vector=list(vector if vector is not None else _VECTOR),
        metadata=metadata or {},
    )


def test_resolve_retrieval_plan_native_unsupported_and_fallback() -> None:
    all_modes = frozenset(RetrievalMode)
    request_vector = RetrievalRequest(
        collection="c", mode=RetrievalMode.VECTOR, query_vector=_VECTOR
    )
    plan = resolve_retrieval_plan(
        _capabilities(supported_modes=all_modes), request_vector
    )
    assert plan.execution == "native"
    assert plan.executed_mode is RetrievalMode.VECTOR
    assert plan.degraded is False
    assert plan.degradation_reason is None

    vector_only = _capabilities(
        supported_modes=frozenset({RetrievalMode.VECTOR})
    )
    keyword_request = RetrievalRequest(
        collection="c", mode=RetrievalMode.KEYWORD, query="apple"
    )
    with pytest.raises(RagUnsupportedCapabilityError) as exc_info:
        resolve_retrieval_plan(vector_only, keyword_request)
    message = str(exc_info.value)
    assert "keyword" in message and "vector" in message

    hybrid_request = RetrievalRequest(
        collection="c",
        mode=RetrievalMode.HYBRID,
        query="apple",
        query_vector=_VECTOR,
        allow_degradation=False,
    )
    with pytest.raises(RagUnsupportedCapabilityError) as exc_info:
        resolve_retrieval_plan(vector_only, hybrid_request)
    assert "hybrid" in str(exc_info.value)

    both_channels = _capabilities(
        supported_modes=frozenset(
            {RetrievalMode.VECTOR, RetrievalMode.KEYWORD}
        )
    )
    with pytest.raises(RagUnsupportedCapabilityError):
        resolve_retrieval_plan(both_channels, hybrid_request)

    degraded_request = hybrid_request.model_copy(
        update={"allow_degradation": True}
    )
    fallback = resolve_retrieval_plan(both_channels, degraded_request)
    assert fallback.execution == "fusion_fallback"
    assert fallback.executed_mode is RetrievalMode.HYBRID
    assert fallback.degraded is True
    assert fallback.degradation_reason


def test_ensure_filter_and_filter_delete_capabilities() -> None:
    caps = _capabilities(
        supported_filter_operators=frozenset({FilterOperator.EQ})
    )
    ensure_filter_supported(caps, None)
    ensure_filter_supported(
        caps,
        MetadataFilter(
            conditions=[FilterCondition(field="tag", value="fruit")]
        ),
    )

    with pytest.raises(RagUnsupportedCapabilityError) as exc_info:
        ensure_filter_supported(
            caps,
            MetadataFilter(
                conditions=[
                    FilterCondition(
                        field="num", operator=FilterOperator.GTE, value=3
                    )
                ]
            ),
        )
    message = str(exc_info.value)
    assert "gte" in message and "eq" in message

    with pytest.raises(RagUnsupportedCapabilityError):
        ensure_filter_supported(
            caps,
            MetadataFilter(
                conditions=[
                    FilterCondition(field="tag", value="fruit"),
                    FilterCondition(
                        field="tag", operator=FilterOperator.IN, value=["a"]
                    ),
                ]
            ),
        )

    ensure_filter_delete_supported(
        _capabilities(supports_filter_delete=True)
    )
    with pytest.raises(RagUnsupportedCapabilityError):
        ensure_filter_delete_supported(
            _capabilities(supports_filter_delete=False)
        )


def test_service_hybrid_fallback_marks_degraded_and_fuses() -> None:
    backend = _CapsBackend(
        supported_modes=frozenset(
            {RetrievalMode.VECTOR, RetrievalMode.KEYWORD}
        ),
        supported_filter_operators=frozenset(FilterOperator),
    )
    service = RagService(backend)
    service.ensure_collection("c", dimension=4)
    service.upsert(
        "c",
        [
            _doc("a", "apple banana"),
            _doc("b", "carrot", vector=[0.0, 1.0, 0.0, 0.0]),
            _doc("c", "apple pie", vector=[0.8, 0.2, 0.0, 0.0]),
        ],
    )

    request = RetrievalRequest(
        collection="c",
        mode=RetrievalMode.HYBRID,
        query="apple",
        query_vector=_VECTOR,
        top_k=5,
        allow_degradation=True,
    )
    result = service.retrieve(request)
    assert result.requested_mode is RetrievalMode.HYBRID
    assert result.executed_mode is RetrievalMode.HYBRID
    assert result.degraded is True
    assert result.degradation_reason
    assert [item.id for item in result.items] == ["a", "c", "b"]
    assert result.items[0].score == pytest.approx(1.0)
    assert backend.retrieve_calls == 2

    limited = service.retrieve(
        request.model_copy(update={"top_k": 1})
    )
    assert len(limited.items) == 1
    assert limited.items[0].id == "a"

    threshold = service.retrieve(
        request.model_copy(update={"min_score": 0.9})
    )
    assert {item.id for item in threshold.items} == {"a", "c"}

    with pytest.raises(RagUnsupportedCapabilityError):
        service.retrieve(
            request.model_copy(update={"allow_degradation": False})
        )


def test_service_vector_and_keyword_never_degrade() -> None:
    backend = _CapsBackend(
        supported_modes=frozenset({RetrievalMode.VECTOR})
    )
    service = RagService(backend)
    service.ensure_collection("c", dimension=4)
    with pytest.raises(RagUnsupportedCapabilityError) as exc_info:
        service.retrieve(
            RetrievalRequest(
                collection="c",
                mode=RetrievalMode.KEYWORD,
                query="apple",
                allow_degradation=True,
            )
        )
    assert "keyword" in str(exc_info.value)
    assert backend.retrieve_calls == 0

    with pytest.raises(RagUnsupportedCapabilityError):
        service.retrieve(
            RetrievalRequest(
                collection="c",
                mode=RetrievalMode.HYBRID,
                query="apple",
                query_vector=_VECTOR,
                allow_degradation=True,
            )
        )


def test_service_filter_operator_and_filter_delete_prechecked() -> None:
    backend = _CapsBackend(
        supported_modes=frozenset(RetrievalMode),
        supported_filter_operators=frozenset({FilterOperator.EQ}),
        supports_filter_delete=False,
    )
    service = RagService(backend)
    service.ensure_collection("c", dimension=4)
    service.upsert("c", [_doc("a", "apple", metadata={"tag": "fruit", "num": 1})])

    with pytest.raises(RagUnsupportedCapabilityError) as exc_info:
        service.retrieve(
            RetrievalRequest(
                collection="c",
                mode=RetrievalMode.VECTOR,
                query_vector=_VECTOR,
                filter=MetadataFilter(
                    conditions=[
                        FilterCondition(
                            field="num", operator=FilterOperator.GTE, value=1
                        )
                    ]
                ),
            )
        )
    assert "gte" in str(exc_info.value)
    assert backend.retrieve_calls == 0

    eq_filter = MetadataFilter(
        conditions=[FilterCondition(field="tag", value="fruit")]
    )
    with pytest.raises(RagUnsupportedCapabilityError):
        service.delete("c", filter=eq_filter)

    backend2 = _CapsBackend(
        supported_modes=frozenset(RetrievalMode),
        supported_filter_operators=frozenset({FilterOperator.EQ}),
        supports_filter_delete=True,
    )
    service2 = RagService(backend2)
    service2.ensure_collection("c", dimension=4)
    service2.upsert("c", [_doc("a", "apple", metadata={"tag": "fruit"})])
    with pytest.raises(RagUnsupportedCapabilityError):
        service2.delete(
            "c",
            filter=MetadataFilter(
                conditions=[
                    FilterCondition(
                        field="num", operator=FilterOperator.GTE, value=1
                    )
                ]
            ),
        )
    deleted = service2.delete("c", filter=eq_filter)
    assert deleted.deleted_ids == ["a"]


def test_service_native_hybrid_is_not_degraded() -> None:
    service = RagService(MemoryRagBackend(default_dimension=4))
    service.ensure_collection("c", dimension=4)
    service.upsert("c", [_doc("a", "apple")])
    result = service.retrieve(
        RetrievalRequest(
            collection="c",
            mode=RetrievalMode.HYBRID,
            query="apple",
            query_vector=_VECTOR,
            top_k=5,
        )
    )
    assert result.degraded is False
    assert result.executed_mode is RetrievalMode.HYBRID
    assert result.degradation_reason is None
