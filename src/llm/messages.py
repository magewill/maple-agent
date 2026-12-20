from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import BaseModel

from .contracts import ChatRequest


def to_langchain_messages(request: ChatRequest) -> list[BaseMessage]:
    """将 Pydantic 对话契约转换为 LangChain 消息列表。"""
    messages: list[BaseMessage] = []
    for message in request.history:
        match message.role:
            case "user":
                messages.append(HumanMessage(content=message.content))
            case "assistant":
                messages.append(AIMessage(content=message.content))
            case "system":
                messages.append(SystemMessage(content=message.content))
    messages.append(HumanMessage(content=request.prompt))
    return messages


def messages_to_trace(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """将 LangChain 消息列表转换为可记录到追踪系统的结构。"""
    return [message_to_trace(message) for message in messages]


def message_to_trace(message: BaseMessage) -> dict[str, Any]:
    """将单条 LangChain 消息转换为可记录到追踪系统的结构。"""
    if isinstance(message, HumanMessage):
        role = "user"
    elif isinstance(message, AIMessage):
        role = "assistant"
    elif isinstance(message, SystemMessage):
        role = "system"
    elif isinstance(message, ToolMessage):
        role = "tool"
    else:
        role = message.type
    data: dict[str, Any] = {"role": role, "content": message.content}
    if message.name:
        data["name"] = message.name
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        data["tool_calls"] = tool_calls
    tool_call_id = getattr(message, "tool_call_id", None)
    if tool_call_id:
        data["tool_call_id"] = tool_call_id
    return data


def content_to_text(content: object) -> str:
    """将模型消息 content 统一提取为纯文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in cast(list[object], content):
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                block = cast(dict[str, object], item)
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        if parts:
            return "".join(parts)
    return str(cast(object, content))


def trace_output(value: object) -> object:
    """将结构化输出模型转换为可记录到追踪系统的结构。"""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return value
