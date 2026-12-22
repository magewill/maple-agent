from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any, cast

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig

from .config import LLMSettings
from .contracts import (
    ChatCompletedEvent,
    ChatRequest,
    ChatResponse,
    ChatStreamEvent,
    ProviderCapabilities,
    ProviderCapability,
    TextDeltaEvent,
)
from .errors import LLMCancelledError, LLMError
from .messages import (
    content_to_text,
    extract_finish_reason,
    extract_model_name,
    to_langchain_messages,
    usage_from_message,
)
from .provider import ensure_capability
from .registry import ProviderRegistry
from .tracing import (
    trace_content_output,
    trace_messages_payload,
    trace_usage_payload,
)
from ._client_runtime import _ClientRuntimeMixin


class _ClientStreamMixin(_ClientRuntimeMixin):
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
            "callbacks": self._build_callbacks(options.callbacks)
        }
        messages = to_langchain_messages(request)
        started = time.perf_counter()
        with self._trace(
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
                self._build_callbacks, options.callbacks
            )
        }
        messages = to_langchain_messages(request)
        started = time.perf_counter()
        with self._trace(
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
