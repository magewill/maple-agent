from __future__ import annotations

import os
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any

from .config import load_env

ENV_LANGFUSE_PUBLIC_KEY = "LANGFUSE_PUBLIC_KEY"
ENV_LANGFUSE_SECRET_KEY = "LANGFUSE_SECRET_KEY"
ENV_LANGFUSE_TRACING_ENABLED = "LANGFUSE_TRACING_ENABLED"


def is_tracing_enabled() -> bool:
    """仅当 Langfuse 公私钥都存在且未被 LANGFUSE_TRACING_ENABLED 关闭时启用追踪。"""
    load_env()
    if os.environ.get(ENV_LANGFUSE_TRACING_ENABLED, "true").strip().lower() == "false":
        return False
    return bool(
        os.environ.get(ENV_LANGFUSE_PUBLIC_KEY)
        and os.environ.get(ENV_LANGFUSE_SECRET_KEY)
    )


def check_tracing_auth() -> bool:
    """校验 Langfuse 凭据和地址；未启用追踪时返回 False。

    auth_check 是阻塞式网络调用，适合在应用启动或自检时调用，
    校验失败时抛出 RuntimeError。
    """
    if not is_tracing_enabled():
        return False

    from langfuse import get_client

    try:
        return bool(get_client().auth_check())
    except Exception as exc:
        raise RuntimeError(f"Langfuse 鉴权检查失败: {exc}") from exc


def get_langfuse_handler() -> Any | None:
    """创建 Langfuse 的 LangChain 回调处理器；未配置时返回 None。"""
    if not is_tracing_enabled():
        return None
    from langfuse.langchain import CallbackHandler

    return CallbackHandler()


def build_callbacks(callbacks: Sequence[Any] | None = None) -> list[Any]:
    """合并调用方传入的回调与 Langfuse 回调。"""
    result = list(callbacks or [])
    handler = get_langfuse_handler()
    if handler is not None:
        result.append(handler)
    return result


@contextmanager
def trace(name: str, input: Any = None, **kwargs: Any) -> Generator[Any, None, None]:
    """为一段逻辑创建 Langfuse 根观测并返回该观测；未启用追踪时产出 None。

    调用方可在退出上下文前通过 observation.update(output=...) 补充输出；
    发生异常时会记录错误级别与错误信息后再继续抛出。
    """
    if not is_tracing_enabled():
        yield None
        return

    from langfuse import get_client

    with get_client().start_as_current_observation(
        name=name, as_type="span", input=input, **kwargs
    ) as observation:
        try:
            yield observation
        except Exception as exc:
            _ = observation.update(
                level="ERROR",
                status_message=str(exc) or type(exc).__name__,
            )
            raise


def flush_tracing() -> None:
    """刷新 Langfuse 缓冲，短生命周期进程结束前调用。"""
    if not is_tracing_enabled():
        return

    from langfuse import get_client

    get_client().flush()
