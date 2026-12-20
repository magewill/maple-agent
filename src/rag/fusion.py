from __future__ import annotations

from collections.abc import Sequence

from .contracts import RetrievedDocument

RRF_K = 60


def reciprocal_rank_fusion(
    vector_items: Sequence[RetrievedDocument],
    keyword_items: Sequence[RetrievedDocument],
    *,
    top_k: int,
    min_score: float | None = None,
    k: int = RRF_K,
) -> list[RetrievedDocument]:
    """按 Reciprocal Rank Fusion 融合向量与关键词检索结果。

    同一 ID 的内容与元数据优先取向量通道；融合分数按本次最大值归一化到
    [0, 1]，最终按 (-score, id) 确定性排序并应用 min_score 与 top_k。
    """
    if top_k < 1:
        raise ValueError("top_k 必须大于等于 1")
    if k < 1:
        raise ValueError("k 必须大于等于 1")

    documents: dict[str, RetrievedDocument] = {}
    raw_scores: dict[str, float] = {}

    for rank, item in enumerate(vector_items, start=1):
        if item.id not in documents:
            documents[item.id] = item
        raw_scores[item.id] = raw_scores.get(item.id, 0.0) + 1.0 / (k + rank)

    for rank, item in enumerate(keyword_items, start=1):
        if item.id not in documents:
            documents[item.id] = item
        raw_scores[item.id] = raw_scores.get(item.id, 0.0) + 1.0 / (k + rank)

    if not raw_scores:
        return []

    max_raw = max(raw_scores.values())
    fused: list[RetrievedDocument] = []
    for item_id, raw in raw_scores.items():
        normalized = raw / max_raw if max_raw > 0 else 0.0
        score = max(0.0, min(1.0, normalized))
        if min_score is not None and score < min_score:
            continue
        source = documents[item_id]
        fused.append(source.model_copy(update={"score": score}))

    fused.sort(key=lambda item: (-item.score, item.id))
    return fused[:top_k]
