from __future__ import annotations

from .contracts import (
    BackendCapabilities,
    MetadataFilter,
    RetrievalMode,
    RetrievalPlan,
    RetrievalRequest,
)
from .errors import RagUnsupportedCapabilityError


class CapabilityNegotiator:
    """检索能力协商器：计算检索计划并校验后端过滤/删除能力。"""

    def resolve_retrieval_plan(
        self, capabilities: BackendCapabilities, request: RetrievalRequest
    ) -> RetrievalPlan:
        """根据后端能力声明与请求计算执行计划；不支持时显式报错。"""
        mode = request.mode
        supported = capabilities.supported_modes
        if mode in supported:
            return RetrievalPlan(
                execution="native",
                executed_mode=mode,
                degraded=False,
                degradation_reason=None,
            )

        if (
            mode is RetrievalMode.HYBRID
            and request.allow_degradation
            and RetrievalMode.VECTOR in supported
            and RetrievalMode.KEYWORD in supported
        ):
            return RetrievalPlan(
                execution="fusion_fallback",
                executed_mode=RetrievalMode.HYBRID,
                degraded=True,
                degradation_reason="后端不支持原生混合检索，已降级为向量与关键词结果融合",
            )

        supported_names = ", ".join(
            sorted(item.value for item in supported)
        ) or "无"
        raise RagUnsupportedCapabilityError(
            f"后端不支持检索模式 {mode.value}；支持的模式: {supported_names}"
        )

    def ensure_filter_supported(
        self,
        capabilities: BackendCapabilities,
        metadata_filter: MetadataFilter | None,
    ) -> None:
        """校验过滤条件涉及的全部操作符均受后端支持。"""
        if metadata_filter is None:
            return
        unsupported = (
            metadata_filter.operators - capabilities.supported_filter_operators
        )
        if unsupported:
            unsupported_names = ", ".join(
                sorted(item.value for item in unsupported)
            )
            supported_names = ", ".join(
                sorted(
                    item.value
                    for item in capabilities.supported_filter_operators
                )
            )
            raise RagUnsupportedCapabilityError(
                f"后端不支持过滤操作符: {unsupported_names}；"
                f"支持的操作符: {supported_names}"
            )

    def ensure_filter_delete_supported(
        self, capabilities: BackendCapabilities
    ) -> None:
        """校验后端是否支持按过滤条件删除。"""
        if not capabilities.supports_filter_delete:
            raise RagUnsupportedCapabilityError(
                f"后端 {capabilities.backend_id} 不支持按过滤条件删除"
            )


_DEFAULT_NEGOTIATOR = CapabilityNegotiator()


def resolve_retrieval_plan(
    capabilities: BackendCapabilities, request: RetrievalRequest
) -> RetrievalPlan:
    """兼容入口：委托 `CapabilityNegotiator.resolve_retrieval_plan`。"""
    return _DEFAULT_NEGOTIATOR.resolve_retrieval_plan(capabilities, request)


def ensure_filter_supported(
    capabilities: BackendCapabilities,
    metadata_filter: MetadataFilter | None,
) -> None:
    """兼容入口：委托 `CapabilityNegotiator.ensure_filter_supported`。"""
    _DEFAULT_NEGOTIATOR.ensure_filter_supported(capabilities, metadata_filter)


def ensure_filter_delete_supported(
    capabilities: BackendCapabilities,
) -> None:
    """兼容入口：委托 `CapabilityNegotiator.ensure_filter_delete_supported`。"""
    _DEFAULT_NEGOTIATOR.ensure_filter_delete_supported(capabilities)
