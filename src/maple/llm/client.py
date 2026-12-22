from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from types import TracebackType
from typing import Any, Self, cast, override

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel

from . import tracing as _tracing_module
from .config import LLMSettings
from .contracts import ChatRequest, ChatResponse, ChatStreamEvent, ProviderCapabilities
from .registry import ProviderRegistry
from .tracing import (
    _guard_async_generator,
    _guard_generator,
    _tracing_scope,
    build_callbacks,
    trace,
)
from ._client_requests import _ClientRequestMixin
from ._client_runtime import ResponseModelT
from ._client_streaming import _ClientStreamMixin

logger = logging.getLogger(__name__)


class LLMClient(_ClientRequestMixin, _ClientStreamMixin):
    """模型调用服务：封装模型解析、错误映射、结构化输出与追踪。

    构造时可绑定默认模型、回调、配置、提供方注册表、能力声明与
    `enable_tracing`；单次方法参数优先于实例默认值，未提供时按环境配置与
    内置提供方注册表解析模型。支持 `with` / `async with` 上下文管理，退出
    时自动刷新追踪；显式 `enable_tracing=False` 时跳过刷新。
    """

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        callbacks: Sequence[BaseCallbackHandler] | None = None,
        *,
        settings: LLMSettings | None = None,
        registry: ProviderRegistry | None = None,
        capabilities: ProviderCapabilities | None = None,
        enable_tracing: bool | None = None,
    ) -> None:
        self._llm = llm
        self._callbacks = tuple(callbacks) if callbacks is not None else None
        self._settings = settings
        self._registry = registry
        self._capabilities = capabilities
        self._enable_tracing = enable_tracing

    def close(self) -> None:
        """刷新全局追踪缓冲；不关闭底层模型或传输资源。

        实例显式设置 `enable_tracing=False` 时跳过刷新。
        """
        if self._enable_tracing is False:
            return
        _tracing_module.flush_tracing()

    def _close_on_exit(self, exc_type: type[BaseException] | None) -> None:
        try:
            self.close()
        except Exception as exc:  # noqa: BLE001 关闭失败不得覆盖主流程异常
            if exc_type is None:
                raise
            logger.warning(
                "关闭 LLMClient 刷新追踪失败，已忽略: error_type=%s",
                type(exc).__name__,
            )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        _ = (exc, tb)
        self._close_on_exit(exc_type)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        _ = (exc, tb)
        try:
            await asyncio.to_thread(self.close)
        except Exception as close_exc:  # noqa: BLE001 关闭失败不得覆盖主流程异常
            if exc_type is None:
                raise
            logger.warning(
                "关闭 LLMClient 刷新追踪失败，已忽略: error_type=%s",
                type(close_exc).__name__,
            )

    @override
    def _trace(
        self,
        name: str,
        input: Any = None,
        *,
        metadata: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        return trace(name, input, metadata=metadata, **kwargs)

    @override
    def _build_callbacks(
        self, callbacks: Sequence[BaseCallbackHandler] | None = None
    ) -> list[Any]:
        return build_callbacks(callbacks)


    def chat(
        self,
        request: ChatRequest,
        llm: BaseChatModel | None = None,
        callbacks: Sequence[BaseCallbackHandler] | None = None,
        *,
        settings: LLMSettings | None = None,
        registry: ProviderRegistry | None = None,
        capabilities: ProviderCapabilities | None = None,
    ) -> ChatResponse:
        """发送单次对话请求并返回类型化回复与元数据。"""
        with _tracing_scope(self._enable_tracing):
            return self._chat_impl(
                request,
                llm,
                callbacks,
                settings=settings,
                registry=registry,
                capabilities=capabilities,
            )

    async def achat(
        self,
        request: ChatRequest,
        llm: BaseChatModel | None = None,
        callbacks: Sequence[BaseCallbackHandler] | None = None,
        *,
        settings: LLMSettings | None = None,
        registry: ProviderRegistry | None = None,
        capabilities: ProviderCapabilities | None = None,
    ) -> ChatResponse:
        """异步发送单次对话请求。"""
        with _tracing_scope(self._enable_tracing):
            return await self._achat_impl(
                request,
                llm,
                callbacks,
                settings=settings,
                registry=registry,
                capabilities=capabilities,
            )

    def chat_structured(
        self,
        request: ChatRequest,
        schema: type[ResponseModelT],
        llm: BaseChatModel | None = None,
        callbacks: Sequence[BaseCallbackHandler] | None = None,
        *,
        settings: LLMSettings | None = None,
        registry: ProviderRegistry | None = None,
        capabilities: ProviderCapabilities | None = None,
    ) -> ResponseModelT:
        """使用结构化输出调用模型，返回符合 schema 的 Pydantic 模型。"""
        with _tracing_scope(self._enable_tracing):
            return self._chat_structured_impl(
                request,
                schema,
                llm,
                callbacks,
                settings=settings,
                registry=registry,
                capabilities=capabilities,
            )

    async def achat_structured(
        self,
        request: ChatRequest,
        schema: type[ResponseModelT],
        llm: BaseChatModel | None = None,
        callbacks: Sequence[BaseCallbackHandler] | None = None,
        *,
        settings: LLMSettings | None = None,
        registry: ProviderRegistry | None = None,
        capabilities: ProviderCapabilities | None = None,
    ) -> ResponseModelT:
        """异步结构化输出调用。"""
        with _tracing_scope(self._enable_tracing):
            return await self._achat_structured_impl(
                request,
                schema,
                llm,
                callbacks,
                settings=settings,
                registry=registry,
                capabilities=capabilities,
            )

    def stream_chat(
        self,
        request: ChatRequest,
        llm: BaseChatModel | None = None,
        callbacks: Sequence[BaseCallbackHandler] | None = None,
        *,
        settings: LLMSettings | None = None,
        registry: ProviderRegistry | None = None,
        capabilities: ProviderCapabilities | None = None,
    ) -> Iterator[ChatStreamEvent]:
        """流式对话：按序产出增量文本事件与最终完成事件。"""
        yield from _guard_generator(
            self._stream_chat_impl(
                request,
                llm,
                callbacks,
                settings=settings,
                registry=registry,
                capabilities=capabilities,
            ),
            self._enable_tracing,
        )

    async def astream_chat(
        self,
        request: ChatRequest,
        llm: BaseChatModel | None = None,
        callbacks: Sequence[BaseCallbackHandler] | None = None,
        *,
        settings: LLMSettings | None = None,
        registry: ProviderRegistry | None = None,
        capabilities: ProviderCapabilities | None = None,
    ) -> AsyncIterator[ChatStreamEvent]:
        """异步流式对话。"""
        inner = _guard_async_generator(
            self._astream_chat_impl(
                request,
                llm,
                callbacks,
                settings=settings,
                registry=registry,
                capabilities=capabilities,
            ),
            self._enable_tracing,
        )
        try:
            async for event in inner:
                yield event
        finally:
            aclose = getattr(inner, "aclose", None)
            if callable(aclose):
                try:
                    await cast(Any, aclose)()
                except (Exception, asyncio.CancelledError):
                    pass


_DEFAULT_CLIENT = LLMClient()


def chat(
    request: ChatRequest,
    llm: BaseChatModel | None = None,
    callbacks: Sequence[BaseCallbackHandler] | None = None,
    *,
    settings: LLMSettings | None = None,
    registry: ProviderRegistry | None = None,
    capabilities: ProviderCapabilities | None = None,
) -> ChatResponse:
    """兼容入口：委托 `LLMClient.chat`，保持既有函数式调用契约。"""
    return _DEFAULT_CLIENT.chat(
        request,
        llm,
        callbacks,
        settings=settings,
        registry=registry,
        capabilities=capabilities,
    )


async def achat(
    request: ChatRequest,
    llm: BaseChatModel | None = None,
    callbacks: Sequence[BaseCallbackHandler] | None = None,
    *,
    settings: LLMSettings | None = None,
    registry: ProviderRegistry | None = None,
    capabilities: ProviderCapabilities | None = None,
) -> ChatResponse:
    """兼容入口：委托 `LLMClient.achat`。"""
    return await _DEFAULT_CLIENT.achat(
        request,
        llm,
        callbacks,
        settings=settings,
        registry=registry,
        capabilities=capabilities,
    )


def chat_structured(
    request: ChatRequest,
    schema: type[ResponseModelT],
    llm: BaseChatModel | None = None,
    callbacks: Sequence[BaseCallbackHandler] | None = None,
    *,
    settings: LLMSettings | None = None,
    registry: ProviderRegistry | None = None,
    capabilities: ProviderCapabilities | None = None,
) -> ResponseModelT:
    """兼容入口：委托 `LLMClient.chat_structured`。"""
    return _DEFAULT_CLIENT.chat_structured(
        request,
        schema,
        llm,
        callbacks,
        settings=settings,
        registry=registry,
        capabilities=capabilities,
    )


async def achat_structured(
    request: ChatRequest,
    schema: type[ResponseModelT],
    llm: BaseChatModel | None = None,
    callbacks: Sequence[BaseCallbackHandler] | None = None,
    *,
    settings: LLMSettings | None = None,
    registry: ProviderRegistry | None = None,
    capabilities: ProviderCapabilities | None = None,
) -> ResponseModelT:
    """兼容入口：委托 `LLMClient.achat_structured`。"""
    return await _DEFAULT_CLIENT.achat_structured(
        request,
        schema,
        llm,
        callbacks,
        settings=settings,
        registry=registry,
        capabilities=capabilities,
    )


def stream_chat(
    request: ChatRequest,
    llm: BaseChatModel | None = None,
    callbacks: Sequence[BaseCallbackHandler] | None = None,
    *,
    settings: LLMSettings | None = None,
    registry: ProviderRegistry | None = None,
    capabilities: ProviderCapabilities | None = None,
) -> Iterator[ChatStreamEvent]:
    """兼容入口：委托 `LLMClient.stream_chat`。"""
    yield from _DEFAULT_CLIENT.stream_chat(
        request,
        llm,
        callbacks,
        settings=settings,
        registry=registry,
        capabilities=capabilities,
    )


async def astream_chat(
    request: ChatRequest,
    llm: BaseChatModel | None = None,
    callbacks: Sequence[BaseCallbackHandler] | None = None,
    *,
    settings: LLMSettings | None = None,
    registry: ProviderRegistry | None = None,
    capabilities: ProviderCapabilities | None = None,
) -> AsyncIterator[ChatStreamEvent]:
    """兼容入口：委托 `LLMClient.astream_chat`，并向内层流传播 `aclose`。"""
    inner: Any = _DEFAULT_CLIENT.astream_chat(
        request,
        llm,
        callbacks,
        settings=settings,
        registry=registry,
        capabilities=capabilities,
    )
    try:
        async for event in inner:
            yield event
    finally:
        aclose = getattr(inner, "aclose", None)
        if callable(aclose):
            try:
                await cast(Any, aclose)()
            except (Exception, asyncio.CancelledError):
                pass
