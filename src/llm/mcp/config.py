from __future__ import annotations

import json
import os
from typing import Any

from pydantic import ValidationError

from ..config import load_env
from ..errors import LLMConfigurationError
from .contracts import McpServerConfig, McpSettings

ENV_MCP_SERVERS = "MCP_SERVERS"


def _safe_validation_details(exc: ValidationError) -> str:
    # 仅输出字段路径与原因：Pydantic errors() 的 input 可能包含 headers/env 密钥值。
    details: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        details.append(f"{location or 'config'}: {error['msg']}")
    return "; ".join(details)


def load_mcp_settings() -> McpSettings:
    """从环境变量 `MCP_SERVERS` 加载并校验 MCP 服务端配置 JSON。

    支持两种 JSON 形态：
    - 对象：`{"<server_id>": {<McpServerConfig 字段>}, ...}`（自动填充 server_id）；
    - 数组：`[{"server_id": "...", ...}, ...]`。
    """
    load_env()
    raw = os.environ.get(ENV_MCP_SERVERS)
    if raw is None or not raw.strip():
        raise LLMConfigurationError(
            f"缺少环境变量 {ENV_MCP_SERVERS}，请通过环境或 .env 配置 MCP 服务 JSON"
        )
    try:
        payload: Any = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMConfigurationError(
            f"环境变量 {ENV_MCP_SERVERS} 不是合法 JSON"
        ) from exc

    entries: list[dict[str, Any]] = []
    try:
        if isinstance(payload, dict):
            mapping = payload
            for key, value in mapping.items():
                if not isinstance(value, dict):
                    raise LLMConfigurationError(
                        f"环境变量 {ENV_MCP_SERVERS} 中服务 {key} 的配置必须是 JSON 对象"
                    )
                item = dict(value)
                existing_id = item.get("server_id")
                if existing_id is not None and str(existing_id).strip() != str(key).strip():
                    raise LLMConfigurationError(
                        f"环境变量 {ENV_MCP_SERVERS} 中服务 {key} 的 server_id 与键名不一致"
                    )
                item["server_id"] = key
                entries.append(item)
        elif isinstance(payload, list):
            for index, value in enumerate(payload):
                if not isinstance(value, dict):
                    raise LLMConfigurationError(
                        f"环境变量 {ENV_MCP_SERVERS} 第 {index} 项必须是 JSON 对象"
                    )
                entries.append(dict(value))
        else:
            raise LLMConfigurationError(
                f"环境变量 {ENV_MCP_SERVERS} 必须是 JSON 对象或数组"
            )
        servers = [McpServerConfig.model_validate(item) for item in entries]
        return McpSettings(servers=tuple(servers))
    except ValidationError as exc:
        raise LLMConfigurationError(
            f"环境变量 {ENV_MCP_SERVERS} 配置校验失败: {_safe_validation_details(exc)}"
        ) from exc
