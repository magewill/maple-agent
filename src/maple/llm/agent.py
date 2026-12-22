from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, override

from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from .config import DEFAULT_MAX_ITERATIONS
from .contracts import ChatRequest, ChatResponse
from .errors import LLMApprovalRequiredError
from .tracing import _tracing_scope, build_callbacks, trace
from ._agent_approval import _AgentApprovalMixin
from ._agent_execution import _AgentExecutionMixin
from ._agent_state import _AgentStateMixin
from ._agent_streaming import _AgentStreamingMixin


class AgentService(
    _AgentExecutionMixin,
    _AgentStreamingMixin,
    _AgentApprovalMixin,
    _AgentStateMixin,
):
    """统一的 Agent 编排、会话状态与审批恢复服务。

    支持工具/策略/超时/会话存储/回调与 `enable_tracing` 装配、多轮会话、
    结构化输出、流式/异步、副作用审批中断-恢复以及 `decide`/`adecide`
    便捷决定；支持 `with` / `async with` 上下文管理，退出时刷新追踪。
    """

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

    @override
    def _create_agent(self, **kwargs: Any) -> Any:
        return create_agent(**kwargs)


def chat_with_tools(
    request: ChatRequest,
    system_prompt: str,
    tools: Sequence[BaseTool] | None = None,
    llm: BaseChatModel | None = None,
    callbacks: Sequence[BaseCallbackHandler] | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    *,
    enable_tracing: bool | None = None,
) -> ChatResponse:
    """既有兼容入口：委托 AgentService 执行单次无状态 Agent 运行。

    `enable_tracing=False` 关闭本次运行的内部 span 与自动附加回调。
    """
    service = AgentService(
        system_prompt=system_prompt,
        tools=tools,
        llm=llm,
        callbacks=callbacks,
        max_iterations=max_iterations,
        enable_tracing=enable_tracing,
    )
    with _tracing_scope(enable_tracing), trace(
        "chat_with_tools",
        input={
            "message_count": len(request.history) + 1,
            "max_iterations": max_iterations,
        },
        metadata={"operation": "chat_with_tools"},
    ):
        result = service.run(request)
    if result.status == "awaiting_approval":
        raise LLMApprovalRequiredError(
            "副作用工具需要审批，请使用 AgentService.resume 处理",
        )
    return ChatResponse(
        content=result.content,
        finish_reason=result.finish_reason,
        usage=result.usage,
        model=result.model,
        provider=result.provider,
    )
