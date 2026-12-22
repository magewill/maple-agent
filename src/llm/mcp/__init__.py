"""MCP 工具源基座：配置、连接生命周期适配与 LangChain 工具转换。"""

from __future__ import annotations

from .config import ENV_MCP_SERVERS, load_mcp_settings
from .contracts import (
    MCP_TOOL_NAME_MAX_LENGTH,
    McpServerConfig,
    McpSettings,
    McpTransport,
    normalize_mcp_tool_name,
)
from .provider import (
    MCP_METADATA_KEY,
    McpAdapter,
    McpAdapterFactory,
    McpToolProvider,
    build_mcp_adapter,
    build_fastmcp_transport,
)

__all__ = [
    "ENV_MCP_SERVERS",
    "MCP_METADATA_KEY",
    "MCP_TOOL_NAME_MAX_LENGTH",
    "McpAdapter",
    "McpAdapterFactory",
    "McpServerConfig",
    "McpSettings",
    "McpToolProvider",
    "McpTransport",
    "build_fastmcp_transport",
    "build_mcp_adapter",
    "load_mcp_settings",
    "normalize_mcp_tool_name",
]
