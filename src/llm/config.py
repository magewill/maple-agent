from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr

PROJECT_ROOT = Path(__file__).resolve().parents[2]

Provider = Literal["openai", "gemini"]


class LLMSettings(BaseModel):
    """模型调用配置（Pydantic v2）。"""

    model_config = ConfigDict(frozen=True)

    provider: Provider = Field(default="openai", description="模型提供方")
    model: str = Field(..., min_length=1, description="模型名称")
    base_url: str = Field(..., min_length=1, description="模型服务地址")
    api_key: SecretStr = Field(..., description="模型服务 API Key")


def load_env() -> None:
    """显式加载项目根目录下的 .env 文件。"""
    _ = load_dotenv(PROJECT_ROOT / ".env")


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"缺少环境变量 {name}，请在 .env 中配置")
    return value


def load_settings() -> LLMSettings:
    """显式加载环境并构造校验后的模型配置。"""
    load_env()
    provider = os.environ.get("LLM_PROVIDER", "openai").strip().lower()
    if provider not in ("openai", "gemini"):
        raise RuntimeError("环境变量 LLM_PROVIDER 仅支持 openai 或 gemini")
    payload: dict[str, object] = {
        "provider": provider,
        "model": _require("LLM_MODEL"),
        "base_url": _require("LLM_BASE_URL"),
        "api_key": _require("LLM_API_KEY"),
    }
    return LLMSettings.model_validate(payload)


def get_model() -> str:
    """从环境变量读取模型名称。"""
    return load_settings().model


def get_base_url() -> str:
    """从环境变量读取模型服务地址。"""
    return load_settings().base_url


def get_api_key() -> str:
    """从环境变量读取模型服务 API Key。"""
    return load_settings().api_key.get_secret_value()
