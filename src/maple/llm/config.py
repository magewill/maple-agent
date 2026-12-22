from __future__ import annotations

import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
)

from .errors import LLMConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parents[3]

Provider = Literal["openai", "gemini"]

ENV_LLM_PROVIDER = "LLM_PROVIDER"
ENV_LLM_MODEL = "LLM_MODEL"
ENV_LLM_BASE_URL = "LLM_BASE_URL"
ENV_LLM_API_KEY = "LLM_API_KEY"
ENV_LLM_TIMEOUT_SECONDS = "LLM_TIMEOUT_SECONDS"
ENV_LLM_MAX_ITERATIONS = "LLM_MAX_ITERATIONS"
ENV_LLM_HISTORY_MAX_MESSAGES = "LLM_HISTORY_MAX_MESSAGES"
ENV_LLM_TOOL_TIMEOUT_SECONDS = "LLM_TOOL_TIMEOUT_SECONDS"

DEFAULT_PROVIDER = "openai"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_ITERATIONS = 25
DEFAULT_HISTORY_MAX_MESSAGES = 50
DEFAULT_TOOL_TIMEOUT_SECONDS = 10.0


class LLMSettings(BaseModel):
    """模型调用配置（Pydantic v2）。"""

    model_config = ConfigDict(frozen=True)

    provider: str = Field(default=DEFAULT_PROVIDER, description="模型提供方")
    model: str = Field(..., min_length=1, description="模型名称")
    base_url: str = Field(..., min_length=1, description="模型服务地址")
    api_key: SecretStr = Field(..., description="模型服务 API Key")
    timeout_seconds: float = Field(
        default=DEFAULT_TIMEOUT_SECONDS,
        gt=0,
        allow_inf_nan=False,
        description="模型调用超时时间（秒）",
    )
    default_max_iterations: int = Field(
        default=DEFAULT_MAX_ITERATIONS, ge=1, description="Agent 默认迭代上限"
    )
    history_max_messages: int = Field(
        default=DEFAULT_HISTORY_MAX_MESSAGES, ge=1, description="会话历史保留上限"
    )
    tool_timeout_seconds: float = Field(
        default=DEFAULT_TOOL_TIMEOUT_SECONDS,
        gt=0,
        allow_inf_nan=False,
        description="工具调用默认超时时间（秒）",
    )

    @field_validator("provider")
    @classmethod
    def _normalize_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("provider 不能为空白")
        return normalized

    @field_validator("model", "base_url")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("配置项不能为空白")
        return normalized

    @field_validator("api_key")
    @classmethod
    def _validate_api_key(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("api_key 不能为空白")
        return value


class LLMConfig:
    """模型配置加载服务：封装 `.env` 定位、环境变量读取与 `LLMSettings` 校验。"""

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
        return LLMConfig.require_env(name)

    @staticmethod
    def require_env(name: str) -> str:
        """读取必填环境变量；缺失或空白时快速失败并报出变量名。"""
        value = os.environ.get(name)
        if value is None or not value.strip():
            raise LLMConfigurationError(
                f"缺少环境变量 {name}，请通过环境或 .env 配置"
            )
        return value.strip()

    @staticmethod
    def _parse_positive_float(name: str, default: float) -> float:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            return default
        try:
            value = float(raw.strip())
        except ValueError as exc:
            raise LLMConfigurationError(f"环境变量 {name} 必须为正数") from exc
        if not math.isfinite(value) or value <= 0:
            raise LLMConfigurationError(f"环境变量 {name} 必须为正数")
        return value

    @staticmethod
    def _parse_positive_int(name: str, default: int) -> int:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            return default
        try:
            value = int(raw.strip())
        except ValueError as exc:
            raise LLMConfigurationError(f"环境变量 {name} 必须为正整数") from exc
        if value < 1:
            raise LLMConfigurationError(f"环境变量 {name} 必须为正整数")
        return value

    def load_settings(self) -> LLMSettings:
        """显式加载环境并构造校验后的模型配置。"""
        self.load_env()
        raw_provider = os.environ.get(ENV_LLM_PROVIDER)
        if raw_provider is None:
            provider = DEFAULT_PROVIDER
        else:
            provider = raw_provider.strip().lower()
            if not provider:
                raise LLMConfigurationError(
                    f"环境变量 {ENV_LLM_PROVIDER} 不能为空白"
                )

        payload: dict[str, object] = {
            "provider": provider,
            "model": self._read_required(ENV_LLM_MODEL),
            "base_url": self._read_required(ENV_LLM_BASE_URL),
            "api_key": self._read_required(ENV_LLM_API_KEY),
            "timeout_seconds": self._parse_positive_float(
                ENV_LLM_TIMEOUT_SECONDS, DEFAULT_TIMEOUT_SECONDS
            ),
            "default_max_iterations": self._parse_positive_int(
                ENV_LLM_MAX_ITERATIONS, DEFAULT_MAX_ITERATIONS
            ),
            "history_max_messages": self._parse_positive_int(
                ENV_LLM_HISTORY_MAX_MESSAGES, DEFAULT_HISTORY_MAX_MESSAGES
            ),
            "tool_timeout_seconds": self._parse_positive_float(
                ENV_LLM_TOOL_TIMEOUT_SECONDS, DEFAULT_TOOL_TIMEOUT_SECONDS
            ),
        }
        try:
            return LLMSettings.model_validate(payload)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
                for error in exc.errors()
            )
            raise LLMConfigurationError(f"LLM 配置校验失败: {details}") from exc

    def get_model(self) -> str:
        """从环境变量读取模型名称。"""
        return self.load_settings().model

    def get_base_url(self) -> str:
        """从环境变量读取模型服务地址。"""
        return self.load_settings().base_url

    def get_api_key(self) -> str:
        """从环境变量读取模型服务 API Key。"""
        return self.load_settings().api_key.get_secret_value()


_DEFAULT_CONFIG = LLMConfig()


def _resolve_env_path() -> Path | None:
    """兼容辅助：返回默认配置实例的 `.env` 路径。"""
    return _DEFAULT_CONFIG.resolve_env_path()


def load_env() -> None:
    """兼容入口：委托 `LLMConfig.load_env`。"""
    _DEFAULT_CONFIG.load_env()


def require_env(name: str) -> str:
    """兼容入口：委托 `LLMConfig.require_env`。"""
    return LLMConfig.require_env(name)


def load_settings() -> LLMSettings:
    """兼容入口：委托 `LLMConfig.load_settings`，并保留模块级 env 钩子。"""
    return LLMConfig(
        env_loader=load_env, env_reader=require_env
    ).load_settings()


def get_model() -> str:
    """兼容入口：返回 `load_settings().model`。"""
    return load_settings().model


def get_base_url() -> str:
    """兼容入口：返回 `load_settings().base_url`。"""
    return load_settings().base_url


def get_api_key() -> str:
    """兼容入口：返回 `load_settings().api_key`。"""
    return load_settings().api_key.get_secret_value()
