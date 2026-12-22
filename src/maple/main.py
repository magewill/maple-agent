"""Maple Agent Framework 命令行演示入口。"""

from __future__ import annotations

import logging

from maple.llm.agent import AgentService
from maple.llm.contracts import ApprovalDecision, ChatRequest
from maple.llm.errors import LLMTracingError
from maple.llm.tools.after_sales import (
    create_after_sales_request,
    query_after_sales,
)
from maple.llm.tools.order import query_order
from maple.llm.tracing import check_tracing_auth, flush_tracing

logger = logging.getLogger(__name__)

DEFAULT_PROMPT = "我的订单 A1003 收到时商品破损了，请帮我查询订单信息并提交售后申请，原因是商品破损。"
SYSTEM_PROMPT = (
    "你是一个电商客服助手，可以使用订单查询、售后进度查询和售后申请工具。"
    "回答前请先调用工具获取真实数据，不要编造订单信息。"
)
DEMO_SESSION_ID = "demo"


def main() -> None:
    try:
        try:
            _ = check_tracing_auth()
        except LLMTracingError:
            logger.warning("追踪鉴权失败，已降级为空操作")
        service = AgentService(
            system_prompt=SYSTEM_PROMPT,
            tools=[query_order, query_after_sales, create_after_sales_request],
        )
        response = service.run(
            ChatRequest(prompt=DEFAULT_PROMPT), session_id=DEMO_SESSION_ID
        )
        while response.status == "awaiting_approval":
            for pending in response.pending_approvals:
                print(
                    f"待审批工具: {pending.tool_name} "
                    f"调用={pending.tool_call_id} 参数={pending.arguments_summary}"
                )
            # 演示入口自动批准全部待审批工具，仅用于离线演示流程。
            decisions = [
                ApprovalDecision(
                    tool_call_id=pending.tool_call_id, decision="approve"
                )
                for pending in response.pending_approvals
            ]
            response = service.resume(DEMO_SESSION_ID, decisions)
        print(response.content)
    finally:
        flush_tracing()


if __name__ == "__main__":
    main()
