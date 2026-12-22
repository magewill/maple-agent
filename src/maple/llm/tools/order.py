from __future__ import annotations

from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .registry import declare_tool

OrderStatus = Literal["待发货", "已发货", "已完成", "已取消"]


class OrderInput(BaseModel):
    """订单查询工具输入。"""

    order_id: str = Field(min_length=1, description="订单编号，例如 A1001")


class OrderItem(BaseModel):
    """订单中的商品明细。"""

    name: str = Field(description="商品名称")
    quantity: int = Field(ge=1, description="购买数量")
    price: float = Field(ge=0, description="商品单价（元）")


class OrderOutput(BaseModel):
    """订单查询工具输出。"""

    order_id: str = Field(description="订单编号")
    status: OrderStatus = Field(description="订单状态")
    items: list[OrderItem] = Field(description="订单商品明细")
    total_amount: float = Field(ge=0, description="订单总金额（元）")
    tracking_no: str | None = Field(
        default=None, description="物流单号；未发货时为 None"
    )


_ORDERS: dict[str, OrderOutput] = {
    "A1001": OrderOutput(
        order_id="A1001",
        status="待发货",
        items=[OrderItem(name="降噪耳机", quantity=1, price=599.0)],
        total_amount=599.0,
    ),
    "A1002": OrderOutput(
        order_id="A1002",
        status="已发货",
        items=[
            OrderItem(name="机械键盘", quantity=1, price=299.0),
            OrderItem(name="鼠标垫", quantity=1, price=39.0),
        ],
        total_amount=338.0,
        tracking_no="SF1234567890",
    ),
    "A1003": OrderOutput(
        order_id="A1003",
        status="已完成",
        items=[OrderItem(name="显示器", quantity=1, price=1299.0)],
        total_amount=1299.0,
        tracking_no="YT9876543210",
    ),
    "A1004": OrderOutput(
        order_id="A1004",
        status="已完成",
        items=[OrderItem(name="桌面支架", quantity=2, price=89.0)],
        total_amount=178.0,
        tracking_no="JD1111111111",
    ),
}


def get_order(order_id: str) -> OrderOutput:
    """按订单编号获取订单；订单不存在时抛出 ValueError。"""
    order = _ORDERS.get(order_id)
    if order is None:
        raise ValueError(f"未找到订单: {order_id}")
    return order


@tool(args_schema=OrderInput)
def query_order(order_id: str) -> OrderOutput:
    """根据订单编号查询订单状态、商品明细、金额和物流信息。"""
    return get_order(order_id)


_ = declare_tool(query_order, side_effect=False)
