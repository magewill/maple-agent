from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, TypeVar, cast

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import BaseModel

from .contracts import ChatRequest, ChatResponse
from .factory import create_llm
from .messages import (
    content_to_text,
    messages_to_trace,
    to_langchain_messages,
    trace_output,
)
from .tracing import build_callbacks, trace

ResponseModelT = TypeVar("ResponseModelT", bound=BaseModel)


class _StructuredBinder(Protocol):
    def with_structured_output(
        self, schema: type[BaseModel]
    ) -> Runnable[LanguageModelInput, object]: ...


def chat(
    request: ChatRequest,
    llm: BaseChatModel | None = None,
    callbacks: Sequence[BaseCallbackHandler] | None = None,
) -> ChatResponse:
    """发送单次对话请求并返回助手回复。"""
    client = llm or create_llm()
    config: RunnableConfig = {"callbacks": build_callbacks(callbacks)}
    messages = to_langchain_messages(request)
    with trace("chat", input=messages_to_trace(messages)) as observation:
        response = client.invoke(messages, config=config)
        content = content_to_text(response.content)
        if observation is not None:
            _ = observation.update(output=content)
    return ChatResponse(content=content)


def chat_structured(
    request: ChatRequest,
    schema: type[ResponseModelT],
    llm: BaseChatModel | None = None,
    callbacks: Sequence[BaseCallbackHandler] | None = None,
) -> ResponseModelT:
    """使用结构化输出调用模型，返回符合 schema 的 Pydantic 模型。"""
    client = llm or create_llm()
    binder = cast(_StructuredBinder, client)
    structured_model = binder.with_structured_output(schema)
    config: RunnableConfig = {"callbacks": build_callbacks(callbacks)}
    messages = to_langchain_messages(request)
    trace_input: dict[str, Any] = {
        "messages": messages_to_trace(messages),
        "response_schema": schema.model_json_schema(),
    }

    with trace("chat_structured", input=trace_input) as observation:
        result = structured_model.invoke(messages, config=config)
        typed_result = cast(ResponseModelT, result)
        if observation is not None:
            _ = observation.update(output=trace_output(typed_result))

    return typed_result
