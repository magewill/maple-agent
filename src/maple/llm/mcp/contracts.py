from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import TypeVar
from urllib.parse import urlparse

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_serializer,
    field_validator,
    model_validator,
)

from ..contracts import ToolDeclaration

MCP_SERVER_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
MCP_TOOL_NAME_MAX_LENGTH = 64
_KeyT = TypeVar("_KeyT")
_ValueT = TypeVar("_ValueT")


def _freeze_mapping(value: Mapping[_KeyT, _ValueT]) -> Mapping[_KeyT, _ValueT]:
    return MappingProxyType(dict(value))


class McpTransport(StrEnum):
    """MCP 传输方式。"""

    STDIO = "stdio"
    HTTP = "http"
    SSE = "sse"


class McpServerConfig(BaseModel):
    """单个 MCP 服务端连接与工具导入配置（冻结模型，容器不可变）。"""

    model_config = ConfigDict(
        frozen=True,
        hide_input_in_errors=True,
        extra="forbid",
        arbitrary_types_allowed=True,
    )

    server_id: str = Field(
        min_length=1,
        description="服务端标识，用于工具命名空间前缀（字母数字开头，允许下划线、连字符）",
    )
    transport: McpTransport = Field(description="传输方式：stdio / http / sse")
    enabled: bool = Field(default=True, description="是否启用该服务端")
    command: str | None = Field(
        default=None, description="stdio 传输的可执行命令"
    )
    args: tuple[str, ...] = Field(default=(), description="stdio 命令参数")
    env: Mapping[str, SecretStr] = Field(
        default_factory=dict,
        validate_default=True,
        description="stdio 子进程环境变量（按需显式传递，不可变映射）",
    )
    cwd: str | None = Field(default=None, description="stdio 子进程工作目录")
    url: str | None = Field(default=None, description="http/sse 服务端地址（http/https）")
    headers: Mapping[str, SecretStr] = Field(
        default_factory=dict,
        validate_default=True,
        description="http/sse 请求头（例如 Authorization，不可变映射）",
    )
    timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        allow_inf_nan=False,
        description="MCP 服务连接/工具发现与单次工具调用超时时间（秒）",
    )
    allowed_tools: frozenset[str] | None = Field(
        default=None, description="允许导入的原始 MCP 工具名集合；None 表示不限制"
    )
    denied_tools: frozenset[str] = Field(
        default_factory=frozenset, description="禁止导入的原始 MCP 工具名集合"
    )
    tool_declarations: Mapping[str, ToolDeclaration] = Field(
        default_factory=dict,
        validate_default=True,
        description="按原始 MCP 工具名覆盖副作用/授权范围声明（不可变映射）",
    )
    trust_read_only_hints: bool = Field(
        default=False,
        description="是否信任服务端 annotations.readOnlyHint 作为只读声明（默认不信任）",
    )

    @field_serializer("env", "headers", "tool_declarations")
    def _serialize_mappings(
        self, value: Mapping[str, object]
    ) -> dict[str, object]:
        return dict(value)

    @field_validator("server_id")
    @classmethod
    def _validate_server_id(cls, value: str) -> str:
        normalized = value.strip()
        if not MCP_SERVER_ID_PATTERN.match(normalized):
            raise ValueError("server_id 仅允许字母、数字、下划线和连字符，且以字母或数字开头")
        return normalized

    @field_validator("command", "cwd", "url")
    @classmethod
    def _strip_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("配置值不能为空白")
        return normalized

    @field_validator("args")
    @classmethod
    def _validate_args(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for item in value:
            if not item.strip():
                raise ValueError("args 不能包含空白参数")
        return value

    @field_validator("timeout_seconds", mode="before")
    @classmethod
    def _reject_bool_timeout(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("timeout_seconds 必须为正数，不能是布尔值")
        return value

    @field_validator("env", "headers")
    @classmethod
    def _validate_secret_maps(
        cls, value: Mapping[str, SecretStr]
    ) -> Mapping[str, SecretStr]:
        normalized: dict[str, SecretStr] = {}
        for key, secret in value.items():
            name = str(key).strip()
            if not name:
                raise ValueError("环境变量/请求头名称不能为空白")
            if name in normalized:
                raise ValueError(f"环境变量/请求头名称去空白后重复: {name}")
            if not secret.get_secret_value().strip():
                raise ValueError("环境变量/请求头值不能为空白")
            normalized[name] = secret
        return _freeze_mapping(normalized)

    @field_validator("allowed_tools", "denied_tools")
    @classmethod
    def _validate_tool_filter(
        cls, value: frozenset[str] | None
    ) -> frozenset[str] | None:
        if value is None:
            return None
        normalized: set[str] = set()
        for item in value:
            name = item.strip()
            if not name:
                raise ValueError("工具过滤名称不能为空白")
            normalized.add(name)
        return frozenset(normalized)

    @field_validator("tool_declarations")
    @classmethod
    def _validate_tool_declarations(
        cls, value: Mapping[str, ToolDeclaration]
    ) -> Mapping[str, ToolDeclaration]:
        normalized: dict[str, ToolDeclaration] = {}
        for key, declaration in value.items():
            name = str(key).strip()
            if not name:
                raise ValueError("工具声明名称不能为空白")
            if name in normalized:
                raise ValueError(f"工具声明名称去空白后重复: {name}")
            normalized[name] = declaration
        return _freeze_mapping(normalized)

    @model_validator(mode="after")
    def _validate_transport_fields(self) -> McpServerConfig:
        if self.transport is McpTransport.STDIO:
            if self.command is None:
                raise ValueError("stdio 传输必须提供 command")
            if self.url is not None:
                raise ValueError("stdio 传输不能提供 url")
            if self.headers:
                raise ValueError("stdio 传输不支持 headers")
            return self
        if self.url is None:
            raise ValueError(f"{self.transport.value} 传输必须提供 url")
        if any(char.isspace() for char in self.url):
            raise ValueError("url 不能包含空白字符")
        parsed = urlparse(self.url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("url 必须为合法的 http/https 地址")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("url 不得内嵌用户名或密码，请使用 headers 传递凭据")
        try:
            hostname = parsed.hostname
            port = parsed.port
        except ValueError as exc:
            raise ValueError("url 主机或端口不合法") from exc
        if (
            hostname is None
            or not hostname
            or hostname.startswith(".")
            or hostname.endswith(".")
            or ".." in hostname
        ):
            raise ValueError("url 必须包含合法主机名")
        if port is not None and not (1 <= port <= 65535):
            raise ValueError("url 端口必须在 1-65535 之间")
        if self.command is not None or self.args or self.env or self.cwd is not None:
            raise ValueError(f"{self.transport.value} 传输不支持 stdio 字段")
        return self


class McpSettings(BaseModel):
    """MCP 服务端配置集合。"""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True, extra="forbid")

    servers: tuple[McpServerConfig, ...] = Field(
        default_factory=tuple, description="按顺序排列的 MCP 服务端配置"
    )

    @model_validator(mode="after")
    def _validate_unique_server_ids(self) -> McpSettings:
        seen: set[str] = set()
        for server in self.servers:
            if server.server_id in seen:
                raise ValueError(f"server_id 重复: {server.server_id}")
            seen.add(server.server_id)
        return self


def normalize_mcp_tool_name(server_id: str, tool_name: str) -> str:
    """生成稳定、符合模型工具名约束的命名空间工具名。"""
    raw = f"{server_id}__{tool_name}"
    sanitized = re.sub(r"[^A-Za-z0-9_-]", "_", raw)
    if len(sanitized) <= MCP_TOOL_NAME_MAX_LENGTH:
        return sanitized
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"{sanitized[: MCP_TOOL_NAME_MAX_LENGTH - 9]}_{digest}"
