from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from .config import LLMSettings
from .contracts import ChatRequest, ChatResponse, ProviderCapabilities
from .errors import (
    LLMCancelledError,
    LLMError,
    LLMStructuredOutputError,
)
from .messages import (
    content_to_text,
    extract_finish_reason,
    extract_model_name,
    to_langchain_messages,
    usage_from_message,
)
from .registry import ProviderRegistry
from .tracing import (
    trace_content_output,
    trace_messages_payload,
    trace_structured_payload,
    trace_usage_payload,
)
from ._client_runtime import ResponseModelT, _ClientRuntimeMixin


class _ClientRequestMixin(_ClientRuntimeMixin):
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
            "callbacks": self._build_callbacks(options.callbacks)
        }
        messages = to_langchain_messages(request)
        started = time.perf_counter()
        with self._trace(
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
            "callbacks": self._build_callbacks(options.callbacks)
        }
        messages = to_langchain_messages(request)
        started = time.perf_counter()
        with self._trace(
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
