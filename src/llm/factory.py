from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from .config import LLMSettings, load_settings


def create_llm(settings: LLMSettings | None = None) -> BaseChatModel:
    """创建模型客户端；模型与提供方选择集中在此工厂和配置层。"""
    resolved = settings or load_settings()
    if resolved.provider == "openai":
        return ChatOpenAI(
            model=resolved.model,
            base_url=resolved.base_url,
            api_key=resolved.api_key,
        )
    if resolved.provider == "gemini":
        raise RuntimeError(
            "LLM_PROVIDER=gemini 当前不可用：已安装的 langchain-gemini 0.1.1 未提供模型实现，"
            "请更换提供方或修订宪法依赖约束"
        )
    raise RuntimeError(f"不支持的模型提供方: {resolved.provider}")
