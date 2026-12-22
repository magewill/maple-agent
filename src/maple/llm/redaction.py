from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any

ENV_SECRET_KEYS = (
    "LLM_API_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
)

_SENSITIVE_KEY_PATTERN = re.compile(
    r"(?i)^(api[_-]?key|token|secret|password|authorization|dsn|connection[_-]?string|access[_-]?token)$"
)
_SECRET_PATTERN = re.compile(
    r"""(?i)(["']?\b(?:api[_-]?key|token|secret|password|authorization|access[_-]?token)\b["']?\s*[:=]\s*["']?)[^\s,;"'&}]+"""
)
_AUTHORIZATION_PATTERN = re.compile(
    r"""(?i)(["']?\bauthorization\b["']?\s*[:=]\s*["']?)(?:(?:bearer|basic|token)\s+)?[^\s,;"'&}]+"""
)
_URL_CREDENTIALS_PATTERN = re.compile(
    r"(?i)([a-z][a-z0-9+.-]*://)([^/\s:@]+):([^/\s@]+)@"
)


def configured_secrets() -> list[str]:
    """返回当前环境中已配置的非空密钥值（用于脱敏替换）。"""
    secrets: list[str] = []
    for key in ENV_SECRET_KEYS:
        value = os.environ.get(key)
        if value is not None and value.strip():
            secrets.append(value.strip())
    return sorted(set(secrets), key=len, reverse=True)


def redact_text(text: str) -> str:
    """脱敏文本中的已配置密钥、键值模式与连接串凭据。"""
    redacted = text
    for secret in configured_secrets():
        redacted = redacted.replace(secret, "[REDACTED]")
    redacted = _URL_CREDENTIALS_PATTERN.sub(
        lambda match: f"{match.group(1)}{match.group(2)}:[REDACTED]@",
        redacted,
    )
    redacted = _AUTHORIZATION_PATTERN.sub(
        lambda match: f"{match.group(1)}[REDACTED]",
        redacted,
    )
    return _SECRET_PATTERN.sub(
        lambda match: f"{match.group(1)}[REDACTED]",
        redacted,
    )


def redact_value(value: object) -> object:
    """递归脱敏字符串、映射、序列与 Pydantic 模型中的敏感信息。"""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, Mapping):
        mapping = value
        result: dict[str, Any] = {}
        for key, item in mapping.items():
            key_text = str(key)
            if _SENSITIVE_KEY_PATTERN.search(key_text):
                result[key_text] = "[REDACTED]" if item is not None else None
            else:
                result[key_text] = redact_value(item)
        return result
    if isinstance(value, (list, tuple)):
        return [redact_value(item) for item in value]
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump(mode="json")
        return redact_value(dumped)
    return value
