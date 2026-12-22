from __future__ import annotations

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .registry import declare_tool


class WeatherInput(BaseModel):
    """天气查询工具输入。"""

    city: str = Field(min_length=1, description="要查询天气的城市名称")


class WeatherOutput(BaseModel):
    """天气查询工具输出。"""

    city: str = Field(description="城市名称")
    weather: str = Field(description="天气描述")


@tool(args_schema=WeatherInput)
def get_weather(city: str) -> WeatherOutput:
    """获取指定城市的天气。"""
    return WeatherOutput(city=city, weather="晴天")


_ = declare_tool(get_weather, side_effect=False)
