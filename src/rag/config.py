from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .errors import RagConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ENV_RAG_BACKEND = "RAG_BACKEND"
ENV_RAG_EMBEDDING_DIMENSION = "RAG_EMBEDDING_DIMENSION"


class RagSettings(BaseModel):
    """RAG 检索配置。"""

    model_config = ConfigDict(frozen=True)

    backend_id: str = Field(
        min_length=1, description="选中的已注册后端标识（小写）"
    )
    embedding_dimension: int | None = Field(
        default=None, ge=1, description="可选嵌入向量维度"
    )

    @field_validator("backend_id")
    @classmethod
    def _normalize_backend_id(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("backend_id 不能为空白")
        return normalized


def load_env() -> None:
    """显式加载项目根目录下的 .env 文件（允许文件不存在）。"""
    _ = load_dotenv(PROJECT_ROOT / ".env")


def require_env(name: str) -> str:
    """读取必填环境变量；缺失或空白时快速失败并报出变量名。"""
    value = os.environ.get(name)
    if value is None or not value.strip():
        raise RagConfigurationError(f"缺少环境变量 {name}，请通过环境或 .env 配置")
    return value.strip()


def load_rag_settings() -> RagSettings:
    """从环境变量加载并校验 RAG 配置。"""
    load_env()
    backend_id = require_env(ENV_RAG_BACKEND).lower()

    dimension: int | None = None
    raw_dimension = os.environ.get(ENV_RAG_EMBEDDING_DIMENSION)
    if raw_dimension is not None and raw_dimension.strip():
        try:
            parsed_dimension = int(raw_dimension.strip())
        except ValueError as exc:
            raise RagConfigurationError(
                f"环境变量 {ENV_RAG_EMBEDDING_DIMENSION} 必须为正整数"
            ) from exc
        if parsed_dimension < 1:
            raise RagConfigurationError(
                f"环境变量 {ENV_RAG_EMBEDDING_DIMENSION} 必须为正整数"
            )
        dimension = parsed_dimension

    try:
        return RagSettings(
            backend_id=backend_id, embedding_dimension=dimension
        )
    except ValidationError as exc:
        raise RagConfigurationError(f"RAG 配置校验失败: {exc}") from exc
