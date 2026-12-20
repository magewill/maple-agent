from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from ..contracts import ToolResult


class ToolRegistry:
    """工具注册与执行抽象，供 Agent 与后续 MCP 适配复用。"""

    def __init__(self, tools: Iterable[BaseTool] | None = None) -> None:
        self._tools: dict[str, BaseTool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"重复注册工具: {tool.name}")
        self._tools[tool.name] = tool

    @property
    def tools(self) -> list[BaseTool]:
        return list(self._tools.values())

    def get(self, name: str) -> BaseTool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"未知工具: {name}") from exc

    def invoke(
        self,
        name: str,
        arguments: Mapping[str, Any] | BaseModel | None = None,
        *,
        config: RunnableConfig | None = None,
    ) -> ToolResult:
        tool = self.get(name)
        payload = _to_payload(arguments)
        try:
            raw = tool.invoke(input=payload, config=config)
        except Exception as exc:  # noqa: BLE001 工具异常需转为结构化结果
            return ToolResult(
                tool_name=name, content=f"工具 {name} 调用失败: {exc}", is_error=True
            )
        return ToolResult(tool_name=name, content=_to_content(raw))

    async def ainvoke(
        self,
        name: str,
        arguments: Mapping[str, Any] | BaseModel | None = None,
        *,
        config: RunnableConfig | None = None,
    ) -> ToolResult:
        tool = self.get(name)
        payload = _to_payload(arguments)
        try:
            raw = await tool.ainvoke(input=payload, config=config)
        except Exception as exc:  # noqa: BLE001 异步工具异常需转为结构化结果
            return ToolResult(
                tool_name=name, content=f"工具 {name} 调用失败: {exc}", is_error=True
            )
        return ToolResult(tool_name=name, content=_to_content(raw))


def _to_payload(arguments: Mapping[str, Any] | BaseModel | None) -> dict[str, Any]:
    if isinstance(arguments, BaseModel):
        return arguments.model_dump()
    if arguments is None:
        return {}
    return dict(arguments)


def _to_content(value: object) -> str:
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    if isinstance(value, str):
        return value
    return str(value)
