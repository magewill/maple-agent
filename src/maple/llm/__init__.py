"""Maple LLM 与 Agent 能力包的精选公开入口。

主入口（Agent、对话、配置、注册表、安全工具边界与追踪）在此聚合；
契约、错误、MCP 与具体工具实现请从各自所属子模块导入。
"""

from .agent import AgentService, chat_with_tools
from .client import (
    achat,
    achat_structured,
    astream_chat,
    chat,
    chat_structured,
    stream_chat,
)
from .config import load_env, load_settings
from .factory import create_llm
from .registry import ProviderRegistry
from .session import InMemorySessionStore, SessionStore
from .tools.registry import (
    ToolDeclaration,
    ToolPolicy,
    ToolRegistry,
    declare_tool,
)
from .tracing import build_callbacks, flush_tracing, trace

__all__ = [
    "AgentService",
    "InMemorySessionStore",
    "ProviderRegistry",
    "SessionStore",
    "ToolDeclaration",
    "ToolPolicy",
    "ToolRegistry",
    "achat",
    "achat_structured",
    "astream_chat",
    "build_callbacks",
    "chat",
    "chat_structured",
    "chat_with_tools",
    "create_llm",
    "declare_tool",
    "flush_tracing",
    "load_env",
    "load_settings",
    "trace",
]
