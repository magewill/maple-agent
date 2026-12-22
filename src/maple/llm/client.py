from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar, cast

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import BaseModel, ValidationError

from .config import LLMSettings, load_settings
from .contracts import (
    ChatCompletedEvent,
    ChatRequest,
    ChatResponse,
    ChatStreamEvent,
    ProviderCapabilities,
    ProviderCapability,
    TextDeltaEvent,
)
from .errors import (
    LLMCancelledError,
    LLMConnectionError,
    LLMError,
    LLMProviderError,
    LLMStructuredOutputError,
    LLMTimeoutError,
    LLMUnsupportedCapabilityError,
    LLMValidationError,
)
from .factory import create_builtin_provider_registry
from .messages import (
    content_to_text,
    extract_finish_reason,
    extract_model_name,
    to_langchain_messages,
    usage_from_message,
)
from .provider import ProviderAdapter, ensure_capability
from .registry import ProviderRegistry
from .tracing import (
    _guard_async_generator,
    _guard_generator,
    _tracing_scope,
    build_callbacks,
    trace,
    trace_content_output,
    trace_messages_payload,
    trace_structured_payload,
    trace_usage_payload,
)

ResponseModelT = TypeVar("ResponseModelT", bound=BaseModel)


class _StructuredBinder(Protocol):
    def with_structured_output(
        self, schema: type[BaseModel]
    ) -> Runnable[LanguageModelInput, object]: ...


@dataclass(frozen=True)
class _InvocationOptions:
    llm: BaseChatModel | None
    callbacks: Sequence[BaseCallbackHandler] | None
    settings: LLMSettings | None
    registry: ProviderRegistry | None
    capabilities: ProviderCapabilities | None


@dataclass(frozen=True)
class _ResolvedModel:
    model: BaseChatModel
    capabilities: ProviderCapabilities | None
    provider: str | None
    model_name: str | None
    adapter: ProviderAdapter | None

    def classify_exception(self, exc: Exception) -> LLMError:
        if isinstance(exc, LLMError):
            return exc
        if self.adapter is not None:
            try:
                classified = self.adapter.classify_error(exc)
            except Exception:  # noqa: BLE001 适配器异常分类失败不得阻断错误转换
                classified = None
            if isinstance(classified, LLMError):
                return classified
        if isinstance(exc, TimeoutError):
            return LLMTimeoutError("模型调用超时")
        if isinstance(exc, ConnectionError):
            return LLMConnectionError("模型服务连接失败")
        return LLMProviderError("模型调用失败")


class LLMClient:
    """模型调用服务：封装模型解析、错误映射、结构化输出与追踪。

    构造时可绑定默认模型、回调、配置、提供方注册表与能力声明；单次方法参数
    优先于实例默认值，未提供时按环境配置与内置提供方注册表解析模型。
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

    def _options(
        self,
        llm: BaseChatModel | None,
        callbacks: Sequence[BaseCallbackHandler] | None,
        settings: LLMSettings | None,
        registry: ProviderRegistry | None,
        capabilities: ProviderCapabilities | None,
    ) -> _InvocationOptions:
        effective_llm = llm if llm is not None else self._llm
        if capabilities is not None:
            effective_capabilities = capabilities
        elif llm is not None:
            effective_capabilities = None
        else:
            effective_capabilities = self._capabilities
        return _InvocationOptions(
            llm=effective_llm,
            callbacks=callbacks if callbacks is not None else self._callbacks,
            settings=settings if settings is not None else self._settings,
            registry=registry if registry is not None else self._registry,
            capabilities=effective_capabilities,
        )

    def _resolve_model(self, options: _InvocationOptions) -> _ResolvedModel:
        if options.llm is not None:
            if options.capabilities is not None:
                ensure_capability(
                    options.capabilities,
                    ProviderCapability.TIMEOUT,
                    operation="model_resolution",
                )
            return _ResolvedModel(
                model=options.llm,
                capabilities=options.capabilities,
                provider=(
                    options.capabilities.provider_id
                    if options.capabilities is not None
                    else None
                ),
                model_name=None,
                adapter=None,
            )
        resolved_settings = options.settings or load_settings()
        active_registry = (
            options.registry or create_builtin_provider_registry()
        )
        adapter = active_registry.get_adapter(resolved_settings.provider)
        capabilities_value = adapter.capabilities
        if not capabilities_value.supported:
            available = ", ".join(active_registry.supported_ids()) or "无"
            reason = capabilities_value.reason or "未说明原因"
            from .errors import LLMUnsupportedProviderError

            raise LLMUnsupportedProviderError(
                f"模型提供方 {resolved_settings.provider} 当前不受支持: {reason}；"
                f"可用提供方: {available}",
                context={"provider_id": resolved_settings.provider},
            )
        ensure_capability(
            capabilities_value,
            ProviderCapability.TIMEOUT,
            operation="model_resolution",
        )
        model = active_registry.create_model(resolved_settings)
        return _ResolvedModel(
            model=model,
            capabilities=capabilities_value,
            provider=resolved_settings.provider,
            model_name=resolved_settings.model,
            adapter=adapter,
        )

    async def _aresolve_model(self, options: _InvocationOptions) -> _ResolvedModel:
        if options.llm is not None:
            return self._resolve_model(options)
        return await asyncio.to_thread(self._resolve_model, options)

    @staticmethod
    def _duration_ms(started: float) -> float:
        return round((time.perf_counter() - started) * 1000, 3)

    @staticmethod
    def _update_cancelled(
        observation: Any,
        started: float | None = None,
        *,
        duration_ms: float | None = None,
    ) -> None:
        if observation is None:
            return
        elapsed = (
            duration_ms
            if duration_ms is not None
            else (
                LLMClient._duration_ms(started)
                if started is not None
                else None
            )
        )
        output: dict[str, Any] = {"status": "cancelled"}
        if elapsed is not None:
            output["duration_ms"] = elapsed
        _ = observation.update(output=output)

    def _bind_structured(
        self, resolved: _ResolvedModel, schema: type[ResponseModelT]
    ) -> Any:
        if not isinstance(schema, type) or not issubclass(schema, BaseModel):
            raise LLMValidationError(
                "schema 必须是 Pydantic BaseModel 子类",
                context={"operation": "chat_structured"},
            )
        ensure_capability(
            resolved.capabilities,
            ProviderCapability.STRUCTURED_OUTPUT,
            operation="chat_structured",
        )
        binder_factory = getattr(resolved.model, "with_structured_output", None)
        if not callable(binder_factory):
            raise LLMUnsupportedCapabilityError(
                "当前模型不支持结构化输出",
                context={"operation": "chat_structured"},
            )
        try:
            binder = cast(_StructuredBinder, resolved.model)
            return binder.with_structured_output(schema)
        except NotImplementedError as exc:
            raise LLMUnsupportedCapabilityError(
                "当前模型不支持结构化输出",
                context={"operation": "chat_structured"},
            ) from exc
        except Exception as exc:  # noqa: BLE001 边界统一映射
            raise resolved.classify_exception(exc) from exc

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

    def _chat_impl(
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
        options = self._options(
            llm, callbacks, settings, registry, capabilities
        )
        resolved = self._resolve_model(options)
        config: RunnableConfig = {
            "callbacks": build_callbacks(options.callbacks)
        }
        messages = to_langchain_messages(request)
        started = time.perf_counter()
        with trace(
            "chat",
            input=trace_messages_payload(messages),
            metadata={
                "operation": "chat",
                "provider": resolved.provider,
                "model": resolved.model_name,
                "streaming": False,
            },
        ) as observation:
            try:
                response = resolved.model.invoke(messages, config=config)
            except LLMError:
                raise
            except Exception as exc:  # noqa: BLE001 边界统一映射
                raise resolved.classify_exception(exc) from exc
            content = content_to_text(response.content)
            usage = usage_from_message(response)
            finish_reason = extract_finish_reason(response)
            model_name = resolved.model_name or extract_model_name(response)
            if observation is not None:
                _ = observation.update(
                    output=trace_content_output(
                        content,
                        extra={
                            "status": "success",
                            "finish_reason": finish_reason,
                            "duration_ms": self._duration_ms(started),
                            **trace_usage_payload(usage),
                        },
                    )
                )
        return ChatResponse(
            content=content,
            finish_reason=finish_reason,
            usage=usage,
            model=model_name,
            provider=resolved.provider,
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

    async def _achat_impl(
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
        options = self._options(
            llm, callbacks, settings, registry, capabilities
        )
        resolved = await self._aresolve_model(options)
        config: RunnableConfig = {
            "callbacks": await asyncio.to_thread(
                build_callbacks, options.callbacks
            )
        }
        messages = to_langchain_messages(request)
        started = time.perf_counter()
        with trace(
            "chat",
            input=trace_messages_payload(messages),
            metadata={
                "operation": "chat",
                "provider": resolved.provider,
                "model": resolved.model_name,
                "streaming": False,
            },
        ) as observation:
            try:
                response = await resolved.model.ainvoke(messages, config=config)
            except asyncio.CancelledError as exc:
                self._update_cancelled(observation, started)
                raise LLMCancelledError("对话调用已取消") from exc
            except LLMError:
                raise
            except Exception as exc:  # noqa: BLE001 边界统一映射
                raise resolved.classify_exception(exc) from exc
            content = content_to_text(response.content)
            usage = usage_from_message(response)
            finish_reason = extract_finish_reason(response)
            model_name = resolved.model_name or extract_model_name(response)
            if observation is not None:
                _ = observation.update(
                    output=trace_content_output(
                        content,
                        extra={
                            "status": "success",
                            "finish_reason": finish_reason,
                            "duration_ms": self._duration_ms(started),
                            **trace_usage_payload(usage),
                        },
                    )
                )
        return ChatResponse(
            content=content,
            finish_reason=finish_reason,
            usage=usage,
            model=model_name,
            provider=resolved.provider,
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

    def _chat_structured_impl(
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
        options = self._options(
            llm, callbacks, settings, registry, capabilities
        )
        resolved = self._resolve_model(options)
        structured_model = self._bind_structured(resolved, schema)
        config: RunnableConfig = {
            "callbacks": build_callbacks(options.callbacks)
        }
        messages = to_langchain_messages(request)
        started = time.perf_counter()
        with trace(
            "chat_structured",
            input=trace_messages_payload(
                messages, extra={"response_schema": schema.model_json_schema()}
            ),
            metadata={
                "operation": "chat_structured",
                "provider": resolved.provider,
                "model": resolved.model_name,
            },
        ) as observation:
            try:
                result = structured_model.invoke(messages, config=config)
            except LLMError:
                raise
            except (ValidationError, OutputParserException) as exc:
                raise LLMStructuredOutputError(
                    "结构化输出不符合期望模式",
                    context={"operation": "chat_structured"},
                ) from exc
            except Exception as exc:  # noqa: BLE001 边界统一映射
                raise resolved.classify_exception(exc) from exc
            if not isinstance(result, schema):
                raise LLMStructuredOutputError(
                    "结构化输出不符合期望模式",
                    context={"operation": "chat_structured"},
                )
            if observation is not None:
                _ = observation.update(
                    output=trace_structured_payload(
                        result,
                        extra={
                            "status": "success",
                            "duration_ms": self._duration_ms(started),
                        },
                    )
                )
        return result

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

    async def _achat_structured_impl(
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
        options = self._options(
            llm, callbacks, settings, registry, capabilities
        )
        resolved = self._resolve_model(options)
        structured_model = self._bind_structured(resolved, schema)
        config: RunnableConfig = {
            "callbacks": build_callbacks(options.callbacks)
        }
        messages = to_langchain_messages(request)
        started = time.perf_counter()
        with trace(
            "chat_structured",
            input=trace_messages_payload(
                messages, extra={"response_schema": schema.model_json_schema()}
            ),
            metadata={
                "operation": "chat_structured",
                "provider": resolved.provider,
                "model": resolved.model_name,
            },
        ) as observation:
            try:
                result = await structured_model.ainvoke(messages, config=config)
            except asyncio.CancelledError as exc:
                self._update_cancelled(observation, started)
                raise LLMCancelledError("结构化调用已取消") from exc
            except LLMError:
                raise
            except (ValidationError, OutputParserException) as exc:
                raise LLMStructuredOutputError(
                    "结构化输出不符合期望模式",
                    context={"operation": "chat_structured"},
                ) from exc
            except Exception as exc:  # noqa: BLE001 边界统一映射
                raise resolved.classify_exception(exc) from exc
            if not isinstance(result, schema):
                raise LLMStructuredOutputError(
                    "结构化输出不符合期望模式",
                    context={"operation": "chat_structured"},
                )
            if observation is not None:
                _ = observation.update(
                    output=trace_structured_payload(
                        result,
                        extra={
                            "status": "success",
                            "duration_ms": self._duration_ms(started),
                        },
                    )
                )
        return result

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

    def _stream_chat_impl(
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
        options = self._options(
            llm, callbacks, settings, registry, capabilities
        )
        resolved = self._resolve_model(options)
        ensure_capability(
            resolved.capabilities,
            ProviderCapability.STREAMING,
            operation="stream_chat",
        )
        config: RunnableConfig = {
            "callbacks": build_callbacks(options.callbacks)
        }
        messages = to_langchain_messages(request)
        started = time.perf_counter()
        with trace(
            "chat",
            input=trace_messages_payload(messages),
            metadata={
                "operation": "chat",
                "provider": resolved.provider,
                "model": resolved.model_name,
                "streaming": True,
            },
        ) as observation:
            stream_iter: Any = None
            completed = False
            errored = False
            try:
                parts: list[str] = []
                usage = None
                finish_reason: str | None = None
                model_name: str | None = None
                stream_iter = iter(
                    resolved.model.stream(messages, config=config)
                )
                for chunk in stream_iter:
                    text = content_to_text(getattr(chunk, "content", ""))
                    if text:
                        parts.append(text)
                        yield TextDeltaEvent(text=text)
                    chunk_usage = usage_from_message(chunk)
                    if chunk_usage is not None:
                        usage = chunk_usage
                    chunk_finish = extract_finish_reason(chunk)
                    if chunk_finish:
                        finish_reason = chunk_finish
                    chunk_model = extract_model_name(chunk)
                    if chunk_model:
                        model_name = chunk_model
                completed = True
                response = ChatResponse(
                    content="".join(parts),
                    finish_reason=finish_reason,
                    usage=usage,
                    model=resolved.model_name or model_name,
                    provider=resolved.provider,
                )
                if observation is not None:
                    _ = observation.update(
                        output=trace_content_output(
                            response.content,
                            extra={
                                "status": "success",
                                "finish_reason": finish_reason,
                                "duration_ms": self._duration_ms(started),
                                **trace_usage_payload(response.usage),
                            },
                        )
                    )
                yield ChatCompletedEvent(response=response)
            except LLMError:
                errored = True
                raise
            except GeneratorExit:
                raise
            except Exception as exc:  # noqa: BLE001 边界统一映射
                errored = True
                raise resolved.classify_exception(exc) from exc
            finally:
                if stream_iter is not None:
                    close = getattr(stream_iter, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception:  # noqa: BLE001 关闭资源失败不覆盖主结果
                            pass
                if not completed and not errored:
                    self._update_cancelled(observation, started)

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

    async def _astream_chat_impl(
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
        options = self._options(
            llm, callbacks, settings, registry, capabilities
        )
        resolved = await self._aresolve_model(options)
        ensure_capability(
            resolved.capabilities,
            ProviderCapability.STREAMING,
            operation="astream_chat",
        )
        config: RunnableConfig = {
            "callbacks": await asyncio.to_thread(
                build_callbacks, options.callbacks
            )
        }
        messages = to_langchain_messages(request)
        started = time.perf_counter()
        with trace(
            "chat",
            input=trace_messages_payload(messages),
            metadata={
                "operation": "chat",
                "provider": resolved.provider,
                "model": resolved.model_name,
                "streaming": True,
            },
        ) as observation:
            stream_iter: Any = None
            completed = False
            errored = False
            try:
                parts: list[str] = []
                usage = None
                finish_reason: str | None = None
                model_name: str | None = None
                stream_iter = resolved.model.astream(messages, config=config)
                async for chunk in stream_iter:
                    text = content_to_text(getattr(chunk, "content", ""))
                    if text:
                        parts.append(text)
                        yield TextDeltaEvent(text=text)
                    chunk_usage = usage_from_message(chunk)
                    if chunk_usage is not None:
                        usage = chunk_usage
                    chunk_finish = extract_finish_reason(chunk)
                    if chunk_finish:
                        finish_reason = chunk_finish
                    chunk_model = extract_model_name(chunk)
                    if chunk_model:
                        model_name = chunk_model
                completed = True
                response = ChatResponse(
                    content="".join(parts),
                    finish_reason=finish_reason,
                    usage=usage,
                    model=resolved.model_name or model_name,
                    provider=resolved.provider,
                )
                if observation is not None:
                    _ = observation.update(
                        output=trace_content_output(
                            response.content,
                            extra={
                                "status": "success",
                                "finish_reason": finish_reason,
                                "duration_ms": self._duration_ms(started),
                                **trace_usage_payload(response.usage),
                            },
                        )
                    )
                yield ChatCompletedEvent(response=response)
            except asyncio.CancelledError as exc:
                errored = True
                self._update_cancelled(observation, started)
                raise LLMCancelledError("流式对话已取消") from exc
            except LLMError:
                errored = True
                raise
            except GeneratorExit:
                raise
            except Exception as exc:  # noqa: BLE001 边界统一映射
                errored = True
                raise resolved.classify_exception(exc) from exc
            finally:
                if stream_iter is not None:
                    aclose = getattr(stream_iter, "aclose", None)
                    if callable(aclose):
                        try:
                            await cast(Any, aclose)()
                        except (Exception, asyncio.CancelledError):
                            pass
                if not completed and not errored:
                    self._update_cancelled(observation, started)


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
