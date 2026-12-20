from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from .contracts import ChatRequest, ChatResponse
from .factory import create_llm
from .messages import content_to_text, messages_to_trace, to_langchain_messages
from .tools.registry import ToolRegistry
from .tracing import build_callbacks, trace

DEFAULT_MAX_ITERATIONS = 25


def chat_with_tools(
    request: ChatRequest,
    system_prompt: str,
    tools: Sequence[BaseTool] | None = None,
    llm: BaseChatModel | None = None,
    callbacks: Sequence[BaseCallbackHandler] | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> ChatResponse:
    """通过 langchain.agents.create_agent 构造并运行带工具的 Agent，返回最终助手回复。

    max_iterations 映射为 Agent 图执行的 recursion_limit，用于限制工具调用循环。
    """
    if not system_prompt.strip():
        raise ValueError("system_prompt 不能为空")
    if max_iterations < 1:
        raise ValueError("max_iterations 必须大于等于 1")
    model = llm or create_llm()
    registry = ToolRegistry(tools)
    agent = create_agent(
        model=model,
        tools=registry.tools,
        system_prompt=system_prompt,
    )
    config: RunnableConfig = {
        "callbacks": build_callbacks(callbacks),
        "recursion_limit": max_iterations,
    }
    messages = to_langchain_messages(request)
    payload: Any = {"messages": messages}
    trace_input: dict[str, Any] = {
        "system_prompt": system_prompt,
        "messages": messages_to_trace(messages),
        "tools": [convert_to_openai_tool(tool) for tool in registry.tools],
        "max_iterations": max_iterations,
    }

    with trace("chat_with_tools", input=trace_input) as observation:
        raw_result = cast(object, agent.invoke(payload, config=config))
        content = _extract_final_content(raw_result)
        if observation is not None:
            _ = observation.update(output=content)

    return ChatResponse(content=content)


def _extract_final_content(result: object) -> str:
    if not isinstance(result, dict):
        raise RuntimeError("Agent 未返回有效的消息结果")
    state = cast(dict[str, object], result)
    messages = state.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RuntimeError("Agent 未返回有效的消息结果")
    last: object = messages[-1]
    if not isinstance(last, AIMessage):
        raise RuntimeError("Agent 最后一条消息不是 AIMessage")
    return content_to_text(last.content)
