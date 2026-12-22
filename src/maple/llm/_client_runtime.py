from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar, cast

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from .config import LLMSettings, load_settings
from .contracts import ProviderCapabilities, ProviderCapability
from .errors import (
    LLMConnectionError,
    LLMError,
    LLMProviderError,
    LLMTimeoutError,
    LLMUnsupportedCapabilityError,
    LLMValidationError,
)
from .factory import create_builtin_provider_registry
from .provider import ProviderAdapter, ensure_capability
from .registry import ProviderRegistry

ResponseModelT = TypeVar("ResponseModelT", bound=BaseModel)


class _LLMClientBase:
    """LLMClient mixin 共享状态与测试可注入钩子的类型声明。"""

    _llm: BaseChatModel | None = None
    _callbacks: tuple[BaseCallbackHandler, ...] | None = None
    _settings: LLMSettings | None = None
    _registry: ProviderRegistry | None = None
    _capabilities: ProviderCapabilities | None = None
    _enable_tracing: bool | None = None

    def _trace(
        self,
        name: str,
        input: Any = None,
        *,
        metadata: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any: ...

    def _build_callbacks(
        self, callbacks: Sequence[BaseCallbackHandler] | None = None
    ) -> list[Any]: ...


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


class _ClientRuntimeMixin(_LLMClientBase):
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
                _ClientRuntimeMixin._duration_ms(started)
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
