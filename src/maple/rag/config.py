from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .errors import RagConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parents[3]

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


class RagConfig:
    """RAG 配置加载服务：封装 `.env` 定位、环境变量读取与 `RagSettings` 校验。"""

    def __init__(
        self,
        project_root: Path | None = None,
        *,
        env_loader: Callable[[], None] | None = None,
        env_reader: Callable[[str], str] | None = None,
    ) -> None:
        self._project_root = project_root
        self._env_loader = env_loader
        self._env_reader = env_reader

    def _root(self) -> Path:
        return (
            self._project_root
            if self._project_root is not None
            else PROJECT_ROOT
        )

    def resolve_env_path(self) -> Path | None:
        """定位 `.env`：源码/可编辑安装用仓库根，wheel 安装从当前工作目录向上查找。"""
        root = self._root()
        if (root / "pyproject.toml").is_file():
            return root / ".env"
        cwd = Path.cwd()
        for directory in (cwd, *cwd.parents):
            candidate = directory / ".env"
            if candidate.is_file():
                return candidate
        return None

    def load_env(self) -> None:
        """显式加载 `.env` 文件（允许文件不存在）。"""
        if self._env_loader is not None:
            self._env_loader()
            return
        env_path = self.resolve_env_path()
        if env_path is not None:
            _ = load_dotenv(env_path)

    def _read_required(self, name: str) -> str:
        if self._env_reader is not None:
            return self._env_reader(name)
        return RagConfig.require_env(name)

    @staticmethod
    def require_env(name: str) -> str:
        """读取必填环境变量；缺失或空白时快速失败并报出变量名。"""
        value = os.environ.get(name)
        if value is None or not value.strip():
            raise RagConfigurationError(
                f"缺少环境变量 {name}，请通过环境或 .env 配置"
            )
        return value.strip()

    def load_settings(self) -> RagSettings:
        """从环境变量加载并校验 RAG 配置。"""
        self.load_env()
        backend_id = self._read_required(ENV_RAG_BACKEND).lower()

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


_DEFAULT_CONFIG = RagConfig()


def _resolve_env_path() -> Path | None:
    """兼容辅助：返回默认配置实例的 `.env` 路径。"""
    return _DEFAULT_CONFIG.resolve_env_path()


def load_env() -> None:
    """兼容入口：委托 `RagConfig.load_env`。"""
    _DEFAULT_CONFIG.load_env()


def require_env(name: str) -> str:
    """兼容入口：委托 `RagConfig.require_env`。"""
    return RagConfig.require_env(name)


def load_rag_settings() -> RagSettings:
    """兼容入口：委托 `RagConfig.load_settings`，并保留模块级 env 钩子。"""
    return RagConfig(env_loader=load_env, env_reader=require_env).load_settings()
