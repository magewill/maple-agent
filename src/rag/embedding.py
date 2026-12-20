from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class Embedder(Protocol):
    """向量生成抽象；与存储后端解耦。"""

    def embed_query(self, text: str) -> list[float]:
        """将查询文本转换为向量。"""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """批量将文档文本转换为向量（数量与顺序与输入一致）。"""
        ...
