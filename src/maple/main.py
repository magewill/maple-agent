from llm import (
    ChatRequest,
    chat_with_tools,
    check_tracing_auth,
    create_after_sales_request,
    flush_tracing,
    query_after_sales,
    query_order,
)

DEFAULT_PROMPT = "我的订单 A1003 收到时商品破损了，请帮我查询订单信息并提交售后申请，原因是商品破损。"
SYSTEM_PROMPT = (
    "你是一个电商客服助手，可以使用订单查询、售后进度查询和售后申请工具。"
    "回答前请先调用工具获取真实数据，不要编造订单信息。"
)


def main() -> None:
    _ = check_tracing_auth()
    try:
        response = chat_with_tools(
            request=ChatRequest(prompt=DEFAULT_PROMPT),
            system_prompt=SYSTEM_PROMPT,
            tools=[query_order, query_after_sales, create_after_sales_request],
        )
        print(response.content)
    finally:
        flush_tracing()


if __name__ == "__main__":
    main()
