from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from .config import load_env
from .contracts import TokenUsage
from .errors import LLMError, LLMErrorCategory, LLMTracingError
from .messages import messages_to_trace, trace_output
from .redaction import redact_text as _redact_text
from .redaction import redact_value

logger = logging.getLogger(__name__)

ENV_LANGFUSE_PUBLIC_KEY = "LANGFUSE_PUBLIC_KEY"
ENV_LANGFUSE_SECRET_KEY = "LANGFUSE_SECRET_KEY"
ENV_LANGFUSE_TRACING_ENABLED = "LANGFUSE_TRACING_ENABLED"
ENV_LLM_TRACE_CONTENT = "LLM_TRACE_CONTENT"

_TRUTHY = {"1", "true", "yes", "on"}


class TracingService:
    """Langfuse v5 可观测性服务：封装开关、载荷脱敏、span 生命周期与降级。"""

    def __init__(
        self,
        *,
        enabled_probe: Callable[[], bool] | None = None,
        content_probe: Callable[[], bool] | None = None,
        handler_factory: Callable[[], Any | None] | None = None,
        redactor: Callable[[object], object] | None = None,
    ) -> None:
        self._enabled_probe = enabled_probe
        self._content_probe = content_probe
        self._handler_factory = handler_factory
        self._redactor = redactor

    def is_tracing_enabled(self) -> bool:
        """仅当 Langfuse 公私钥都存在且未被 LANGFUSE_TRACING_ENABLED 关闭时启用追踪。"""
        if self._enabled_probe is not None:
            return self._enabled_probe()
        load_env()
        if (
            os.environ.get(ENV_LANGFUSE_TRACING_ENABLED, "true")
            .strip()
            .lower()
            == "false"
        ):
            return False
        return bool(
            os.environ.get(ENV_LANGFUSE_PUBLIC_KEY)
            and os.environ.get(ENV_LANGFUSE_SECRET_KEY)
        )

    def is_content_tracing_enabled(self) -> bool:
        """内容级追踪开关：默认关闭，仅显式开启时记录脱敏后的消息/参数内容。"""
        if self._content_probe is not None:
            return self._content_probe()
        load_env()
        return (
            os.environ.get(ENV_LLM_TRACE_CONTENT, "false")
            .strip()
            .lower()
            in _TRUTHY
        )

    @staticmethod
    def redact_trace_value(value: object) -> object:
        """递归脱敏追踪值中的密钥、连接串与敏感键值。"""
        return redact_value(value)

    def _redact(self, value: object) -> object:
        if self._redactor is not None:
            return self._redactor(value)
        return self.redact_trace_value(value)

    @staticmethod
    def _redact_mapping(extra: Mapping[str, Any]) -> dict[str, Any]:
        redacted = redact_value(dict(extra))
        if isinstance(redacted, dict):
            return {str(key): item for key, item in redacted.items()}
        return dict(extra)

    def trace_messages_payload(
        self,
        messages: Sequence[Any],
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """构造安全的消息追踪输入；仅在内容开关开启时附带脱敏消息内容。"""
        payload: dict[str, Any] = {"message_count": len(messages)}
        if self.is_content_tracing_enabled():
            payload["messages"] = self._redact(
                messages_to_trace(messages)
            )
        if extra:
            payload.update(self._redact_mapping(extra))
        return payload

    def trace_content_output(
        self,
        content: str,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """构造安全的文本输出追踪值；默认只记录长度。"""
        payload: dict[str, Any] = {}
        if self.is_content_tracing_enabled():
            payload["content"] = self._redact(content)
        else:
            payload["content_length"] = len(content)
        if extra:
            payload.update(self._redact_mapping(extra))
        return payload

    def trace_structured_payload(
        self,
        value: object,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """构造安全的结构化输出追踪值；默认不记录字段内容。"""
        enabled = self.is_content_tracing_enabled()
        payload: dict[str, Any] = {"output_recorded": enabled}
        if enabled:
            payload["output"] = self._redact(trace_output(value))
        if extra:
            payload.update(self._redact_mapping(extra))
        return payload

    @staticmethod
    def trace_usage_payload(usage: TokenUsage | None) -> dict[str, Any]:
        """构造追踪用量字段；无用量时显式记录 None，不伪造数值。"""
        if usage is None:
            return {"usage": None}
        return {
            "usage": {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "total_tokens": usage.total_tokens,
            }
        }

    def check_tracing_auth(self) -> bool:
        """校验 Langfuse 凭据和地址；未启用追踪时返回 False。

        auth_check 是阻塞式网络调用，适合在应用启动或自检时调用，
        校验失败时抛出脱敏的 LLMTracingError 并保留原因链。
        """
        if not self.is_tracing_enabled():
            return False

        try:
            from langfuse import get_client

            return bool(get_client().auth_check())
        except Exception as exc:  # noqa: BLE001 追踪边界统一脱敏
            raise LLMTracingError(
                "Langfuse 鉴权检查失败",
                context={"operation": "tracing_auth"},
            ) from exc

    def get_langfuse_handler(self) -> Any | None:
        """创建 Langfuse 的 LangChain 回调处理器；未配置或初始化失败时返回 None。"""
        if self._handler_factory is not None:
            return self._handler_factory()
        if not self.is_tracing_enabled():
            return None
        try:
            from langfuse.langchain import CallbackHandler

            return CallbackHandler()
        except Exception:  # noqa: BLE001 追踪初始化失败不得阻断主流程
            logger.warning("Langfuse 回调初始化失败，已降级为空操作")
            return None

    def build_callbacks(
        self, callbacks: Sequence[Any] | None = None
    ) -> list[Any]:
        """合并调用方传入的回调与 Langfuse 回调。"""
        result = list(callbacks or [])
        handler = self.get_langfuse_handler()
        if handler is not None:
            result.append(handler)
        return result

    @staticmethod
    def _safe_update_error(observation: Any, exc: BaseException) -> None:
        try:
            if isinstance(exc, LLMError):
                status = (
                    "cancelled"
                    if exc.category is LLMErrorCategory.CANCELLED
                    else "error"
                )
                observation.update(
                    level="WARNING" if status == "cancelled" else "ERROR",
                    status_message=_redact_text(str(exc)) or type(exc).__name__,
                    metadata={
                        "status": status,
                        "error_category": exc.category.value,
                        "retryable": exc.retryable,
                    },
                )
            elif isinstance(exc, asyncio.CancelledError):
                observation.update(
                    level="WARNING",
                    status_message="CancelledError",
                    metadata={"status": "cancelled"},
                )
            else:
                observation.update(
                    level="ERROR",
                    status_message=type(exc).__name__,
                    metadata={"status": "error"},
                )
        except Exception:  # noqa: BLE001 追踪更新失败不得覆盖主流程异常
            logger.warning("Langfuse 观测更新失败，已忽略")

    @contextmanager
    def trace(
        self,
        name: str,
        input: Any = None,
        *,
        metadata: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Generator[Any, None, None]:
        """为一段逻辑创建 Langfuse 根观测并返回该观测；未启用或初始化失败时产出 None。

        调用方可在退出上下文前通过 observation.update(output=...) 补充输出；
        发生异常时记录安全错误类别/状态与脱敏消息后再继续抛出。
        """
        if not self.is_tracing_enabled():
            yield None
            return

        observation_kwargs: dict[str, Any] = dict(kwargs)
        if metadata is not None:
            observation_kwargs["metadata"] = redact_value(dict(metadata))
        context_manager: Any = None
        try:
            from langfuse import get_client

            context_manager = get_client().start_as_current_observation(
                name=name,
                as_type="span",
                input=redact_value(input),
                **observation_kwargs,
            )
            observation = context_manager.__enter__()
        except Exception:  # noqa: BLE001 追踪不可用降级为空操作
            logger.warning("Langfuse 追踪初始化失败，已降级为空操作")
            yield None
            return

        exc_info: tuple[Any, Any, Any] = (None, None, None)
        try:
            try:
                yield observation
            except BaseException as exc:
                exc_info = (type(exc), exc, exc.__traceback__)
                self._safe_update_error(observation, exc)
                raise
        finally:
            try:
                context_manager.__exit__(*exc_info)
            except Exception:  # noqa: BLE001 退出观测异常不得改变主流程结果
                logger.warning("Langfuse 观测关闭失败，已忽略")

    def flush_tracing(self) -> None:
        """刷新 Langfuse 缓冲，短生命周期进程结束前调用；失败时降级不中断主流程。"""
        if not self.is_tracing_enabled():
            return

        try:
            from langfuse import get_client

            get_client().flush()
        except Exception:  # noqa: BLE001 刷新失败不得阻断退出流程
            logger.warning("Langfuse 追踪刷新失败，已忽略")


_DEFAULT_TRACING = TracingService()


def is_tracing_enabled() -> bool:
    """兼容入口：委托 `TracingService.is_tracing_enabled`。"""
    return _DEFAULT_TRACING.is_tracing_enabled()


def is_content_tracing_enabled() -> bool:
    """兼容入口：委托 `TracingService.is_content_tracing_enabled`。"""
    return _DEFAULT_TRACING.is_content_tracing_enabled()


def redact_trace_value(value: object) -> object:
    """兼容入口：委托 `TracingService.redact_trace_value`。"""
    return TracingService.redact_trace_value(value)


def trace_messages_payload(
    messages: Sequence[Any],
    *,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """兼容入口：委托 `TracingService.trace_messages_payload`。"""
    return TracingService(
        content_probe=is_content_tracing_enabled,
        redactor=redact_trace_value,
    ).trace_messages_payload(messages, extra=extra)


def trace_content_output(
    content: str,
    *,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """兼容入口：委托 `TracingService.trace_content_output`。"""
    return TracingService(
        content_probe=is_content_tracing_enabled,
        redactor=redact_trace_value,
    ).trace_content_output(content, extra=extra)


def trace_structured_payload(
    value: object,
    *,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """兼容入口：委托 `TracingService.trace_structured_payload`。"""
    return TracingService(
        content_probe=is_content_tracing_enabled,
        redactor=redact_trace_value,
    ).trace_structured_payload(value, extra=extra)


def trace_usage_payload(usage: TokenUsage | None) -> dict[str, Any]:
    """兼容入口：委托 `TracingService.trace_usage_payload`。"""
    return TracingService.trace_usage_payload(usage)


def check_tracing_auth() -> bool:
    """兼容入口：委托 `TracingService.check_tracing_auth`。"""
    return TracingService(
        enabled_probe=is_tracing_enabled
    ).check_tracing_auth()


def get_langfuse_handler() -> Any | None:
    """兼容入口：委托 `TracingService.get_langfuse_handler`。"""
    return TracingService(
        enabled_probe=is_tracing_enabled
    ).get_langfuse_handler()


def build_callbacks(callbacks: Sequence[Any] | None = None) -> list[Any]:
    """兼容入口：委托 `TracingService.build_callbacks`。"""
    return TracingService(
        handler_factory=get_langfuse_handler
    ).build_callbacks(callbacks)


@contextmanager
def trace(
    name: str,
    input: Any = None,
    *,
    metadata: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Generator[Any, None, None]:
    """兼容入口：委托 `TracingService.trace` 上下文管理器。"""
    with TracingService(enabled_probe=is_tracing_enabled).trace(
        name, input, metadata=metadata, **kwargs
    ) as observation:
        yield observation


def flush_tracing() -> None:
    """兼容入口：委托 `TracingService.flush_tracing`。"""
    TracingService(enabled_probe=is_tracing_enabled).flush_tracing()
