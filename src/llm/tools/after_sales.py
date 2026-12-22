from __future__ import annotations

from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .order import get_order
from .registry import declare_tool

AfterSalesStatus = Literal["无售后申请", "处理中", "已完成"]


class AfterSalesQueryInput(BaseModel):
    """售后进度查询工具输入。"""

    order_id: str = Field(min_length=1, description="要查询售后进度的订单编号")


class AfterSalesOutput(BaseModel):
    """售后进度查询工具输出。"""

    order_id: str = Field(description="订单编号")
    status: AfterSalesStatus = Field(description="售后状态")
    service_type: str | None = Field(
        default=None, description="售后类型，例如退款或换货；无售后时为 None"
    )
    progress: str = Field(description="最新处理进度说明")


class AfterSalesRequestInput(BaseModel):
    """提交售后申请工具输入。"""

    order_id: str = Field(min_length=1, description="需要申请售后的订单编号")
    reason: str = Field(min_length=1, description="申请售后的原因")


class AfterSalesTicketOutput(BaseModel):
    """提交售后申请工具输出。"""

    ticket_id: str = Field(description="售后工单编号")
    order_id: str = Field(description="订单编号")
    status: Literal["已受理"] = Field(description="工单状态")
    reason: str = Field(description="申请售后的原因")
    next_step: str = Field(description="后续处理说明")


_AFTER_SALES: dict[str, AfterSalesOutput] = {
    "A1002": AfterSalesOutput(
        order_id="A1002",
        status="处理中",
        service_type="退款",
        progress="商家已受理，等待退款审核",
    ),
}


@tool(args_schema=AfterSalesQueryInput)
def query_after_sales(order_id: str) -> AfterSalesOutput:
    """根据订单编号查询售后申请状态与最新处理进度。"""
    _ = get_order(order_id)
    record = _AFTER_SALES.get(order_id)
    if record is None:
        return AfterSalesOutput(
            order_id=order_id,
            status="无售后申请",
            progress="该订单当前没有售后申请记录",
        )
    return record


@tool(args_schema=AfterSalesRequestInput)
def create_after_sales_request(order_id: str, reason: str) -> AfterSalesTicketOutput:
    """为指定订单提交售后申请并返回受理工单。"""
    _ = get_order(order_id)
    existing = _AFTER_SALES.get(order_id)
    if existing is not None and existing.status == "处理中":
        raise ValueError(
            f"订单 {order_id} 已有处理中的售后申请: {existing.service_type}"
        )
    _AFTER_SALES[order_id] = AfterSalesOutput(
        order_id=order_id,
        status="处理中",
        service_type="售后申请",
        progress=f"已受理，原因：{reason}",
    )
    return AfterSalesTicketOutput(
        ticket_id=f"TK-{order_id}",
        order_id=order_id,
        status="已受理",
        reason=reason,
        next_step="客服将在 24 小时内审核，请留意后续通知",
    )


_ = declare_tool(query_after_sales, side_effect=False)
_ = declare_tool(create_after_sales_request, side_effect=True)
