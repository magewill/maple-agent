from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """一条对话消息。"""

    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant", "system"] = Field(description="消息角色")
    content: str = Field(min_length=1, description="消息内容")


class ChatRequest(BaseModel):
    """对话或 Agent 请求。"""

    model_config = ConfigDict(frozen=True)

    prompt: str = Field(min_length=1, description="本次用户输入")
    history: list[ChatMessage] = Field(
        default_factory=list, description="历史消息列表"
    )


class ChatResponse(BaseModel):
    """对话或 Agent 回复。"""

    model_config = ConfigDict(frozen=True)

    content: str = Field(description="助手回复文本")


class ToolResult(BaseModel):
    """工具执行结果。"""

    model_config = ConfigDict(frozen=True)

    tool_name: str = Field(min_length=1, description="工具名称")
    content: str = Field(description="工具输出文本")
    is_error: bool = Field(default=False, description="是否为工具执行错误")
