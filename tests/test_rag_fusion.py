from __future__ import annotations

import pytest

from maple.rag.contracts import RetrievedDocument
from maple.rag.fusion import reciprocal_rank_fusion


def _doc(
    doc_id: str,
    *,
    content: str | None = None,
    metadata: dict[str, str | int | float | bool] | None = None,
) -> RetrievedDocument:
    return RetrievedDocument(
        id=doc_id,
        content=content or f"content-{doc_id}",
        score=0.5,
        metadata=metadata or {"source": doc_id},
    )


def test_fusion_empty_inputs_returns_empty_list() -> None:
    assert reciprocal_rank_fusion([], [], top_k=5) == []


def test_fusion_rrf_scores_are_merged_and_normalized() -> None:
    vector_items = [_doc("a"), _doc("b")]
    keyword_items = [_doc("b"), _doc("c")]

    fused = reciprocal_rank_fusion(vector_items, keyword_items, top_k=5)

    assert [item.id for item in fused] == ["b", "a", "c"]
    by_id = {item.id: item for item in fused}
    raw_b = 1.0 / 62 + 1.0 / 61
    raw_a = 1.0 / 61
    raw_c = 1.0 / 62
    assert by_id["b"].score == pytest.approx(1.0)
    assert by_id["a"].score == pytest.approx(raw_a / raw_b)
    assert by_id["c"].score == pytest.approx(raw_c / raw_b)
    assert all(0.0 <= item.score <= 1.0 for item in fused)


def test_fusion_deduplicates_and_prefers_vector_channel_payload() -> None:
    vector_items = [_doc("a", content="from-vector", metadata={"ch": "vector"})]
    keyword_items = [_doc("a", content="from-keyword", metadata={"ch": "keyword"})]

    fused = reciprocal_rank_fusion(vector_items, keyword_items, top_k=5)

    assert len(fused) == 1
    assert fused[0].content == "from-vector"
    assert fused[0].metadata == {"ch": "vector"}
    assert fused[0].score == pytest.approx(1.0)


def test_fusion_tie_breaks_deterministically_by_id() -> None:
    vector_items = [_doc("b"), _doc("a")]
    keyword_items = [_doc("a"), _doc("b")]

    fused = reciprocal_rank_fusion(vector_items, keyword_items, top_k=5)

    assert [item.id for item in fused] == ["a", "b"]
    assert fused[0].score == pytest.approx(fused[1].score)


def test_fusion_applies_min_score_and_top_k() -> None:
    vector_items = [_doc("a"), _doc("b"), _doc("c")]
    keyword_items = [_doc("b"), _doc("c")]

    fused = reciprocal_rank_fusion(vector_items, keyword_items, top_k=2)
    assert len(fused) == 2
    assert fused[0].id == "b"

    filtered = reciprocal_rank_fusion(
        vector_items, keyword_items, top_k=5, min_score=0.99
    )
    assert [item.id for item in filtered] == ["b"]

    none_left = reciprocal_rank_fusion(
        vector_items, keyword_items, top_k=5, min_score=1.0
    )
    assert [item.id for item in none_left] == ["b"]


def test_fusion_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="top_k 必须大于等于 1"):
        reciprocal_rank_fusion([], [], top_k=0)
    with pytest.raises(ValueError, match="k 必须大于等于 1"):
        reciprocal_rank_fusion([], [], top_k=1, k=0)
    with pytest.raises(ValueError, match="top_k 必须大于等于 1"):
        reciprocal_rank_fusion([], [], top_k=0, k=0)
    with pytest.raises(ValueError, match="top_k 必须大于等于 1"):
        reciprocal_rank_fusion([], [], top_k=0, k=-1)
