from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any, Literal, cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import BaseModel, ConfigDict, Field

FinishReason = Literal["stop", "tool_calls", "length", "content_filter"]


def make_ai_message(
    content: str = "",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    usage: tuple[int, int] | None = None,
    finish_reason: FinishReason | None = "stop",
    model_name: str | None = "fake-model",
) -> AIMessage:
    """构造带用量与结束原因元数据的脚本化 AIMessage。"""
    usage_metadata = None
    if usage is not None:
        input_tokens, output_tokens = usage
        usage_metadata = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }
    response_metadata: dict[str, Any] = {}
    if finish_reason is not None:
        response_metadata["finish_reason"] = finish_reason
    if model_name is not None:
        response_metadata["model_name"] = model_name
    return AIMessage(
        content=content,
        tool_calls=tool_calls or [],
        usage_metadata=usage_metadata,
        response_metadata=response_metadata,
    )


class ScriptedChatModel(BaseChatModel):
    """离线可脚本化假模型：支持 bind_tools、同步/异步、流式与用量元数据。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    responses: list[AIMessage] = Field(default_factory=list)
    index: int = 0
    bound_tools: list[Any] = Field(default_factory=list)
    recorded_inputs: list[list[BaseMessage]] = Field(default_factory=list)
    errors: list[Exception | None] = Field(default_factory=list)
    stream_chunk_size: int = 4
    async_delay_seconds: float = 0.0
    block_on_generate: bool = False
    block_seconds: float = 0.0
    stream_fail_after_chunks: int | None = None
    stream_error: Exception | None = None

    @property
    def _llm_type(self) -> str:
        return "scripted-chat-model"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:
        _ = kwargs
        self.bound_tools = list(tools)
        return self

    def _current_error(self) -> Exception | None:
        if self.index < len(self.errors):
            return self.errors[self.index]
        return None

    def _next_response(self, messages: list[BaseMessage]) -> AIMessage:
        self.recorded_inputs.append(list(messages))
        error = self._current_error()
        if error is not None:
            self.index += 1
            raise error
        if not self.responses:
            return make_ai_message("")
        response = self.responses[min(self.index, len(self.responses) - 1)]
        self.index += 1
        return response

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        _ = (stop, run_manager, kwargs)
        if self.block_on_generate:
            import time

            time.sleep(self.block_seconds)
        message = self._next_response(messages)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        _ = (stop, run_manager, kwargs)
        message = self._next_response(messages)
        for index, chunk in enumerate(
            _message_to_chunks(message, self.stream_chunk_size)
        ):
            yield chunk
            if (
                self.stream_fail_after_chunks is not None
                and index + 1 >= self.stream_fail_after_chunks
            ):
                raise self.stream_error or RuntimeError("stream interrupted")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        _ = (stop, run_manager, kwargs)
        if self.async_delay_seconds > 0:
            await asyncio.sleep(self.async_delay_seconds)
        if self.block_on_generate:
            import time

            await asyncio.to_thread(time.sleep, self.block_seconds)
        message = self._next_response(messages)
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        _ = (stop, run_manager, kwargs)
        if self.async_delay_seconds > 0:
            await asyncio.sleep(self.async_delay_seconds)
        message = self._next_response(messages)
        for index, chunk in enumerate(
            _message_to_chunks(message, self.stream_chunk_size)
        ):
            await asyncio.sleep(0)
            yield chunk
            if (
                self.stream_fail_after_chunks is not None
                and index + 1 >= self.stream_fail_after_chunks
            ):
                raise self.stream_error or RuntimeError("stream interrupted")


def _message_to_chunks(
    message: AIMessage, chunk_size: int
) -> Iterator[ChatGenerationChunk]:
    content = message.content if isinstance(message.content, str) else str(message.content)
    parts: list[AIMessageChunk] = []
    if content:
        size = max(1, chunk_size)
        for start in range(0, len(content), size):
            parts.append(AIMessageChunk(content=content[start : start + size]))
    if message.tool_calls:
        tool_call_chunks = []
        for index, call in enumerate(message.tool_calls):
            tool_call_chunks.append(
                {
                    "name": call.get("name"),
                    "args": json.dumps(call.get("args", {}), ensure_ascii=False),
                    "id": call.get("id"),
                    "index": index,
                    "type": "tool_call_chunk",
                }
            )
        parts.append(AIMessageChunk(content="", tool_call_chunks=tool_call_chunks))
    if not parts:
        parts.append(AIMessageChunk(content=""))
    last = len(parts) - 1
    for position, chunk in enumerate(parts):
        metadata = message.usage_metadata if position == last else None
        response_metadata = message.response_metadata if position == last else {}
        yield ChatGenerationChunk(
            message=chunk.model_copy(
                update={
                    "usage_metadata": metadata,
                    "response_metadata": response_metadata,
                }
            )
        )


class AlwaysToolCallChatModel(ScriptedChatModel):
    """每轮固定返回同一工具调用的离线假模型，用于确定性验证迭代与审批边界。"""

    tool_name: str = Field(default="conformance_tool", min_length=1)
    tool_args: dict[str, Any] = Field(default_factory=dict)
    call_id_prefix: str = Field(default="call", min_length=1)

    @property
    def _llm_type(self) -> str:
        return "always-tool-call-chat-model"

    def _next_response(self, messages: list[BaseMessage]) -> AIMessage:
        self.recorded_inputs.append(list(messages))
        error = self._current_error()
        if error is not None:
            self.index += 1
            raise error
        call_id = f"{self.call_id_prefix}_{self.index}"
        self.index += 1
        return make_ai_message(
            "",
            tool_calls=[
                {
                    "name": self.tool_name,
                    "args": dict(self.tool_args),
                    "id": call_id,
                }
            ],
            finish_reason="tool_calls",
        )


class SlowSyncTool:
    """测试辅助：可控阻塞同步工具（普通函数，由 @tool 包装）。"""

    @staticmethod
    def wait(seconds: float) -> str:
        import time

        time.sleep(seconds)
        return "waited"


class FailingToolError(RuntimeError):
    """测试辅助异常。"""


def cast_message(message: object) -> AIMessage:
    return cast(AIMessage, message)


class StructuredScriptedModel(ScriptedChatModel):
    """离线结构化输出假模型：可配置返回值、解析异常或绑定异常。"""

    structured_response: Any = None
    structured_error: Exception | None = None
    structured_bind_error: Exception | None = None
    structured_calls: list[Any] = Field(default_factory=list)

    def with_structured_output(
        self, schema: Any, *, include_raw: bool = False, **kwargs: Any
    ) -> Any:
        _ = (include_raw, kwargs)
        self.structured_calls.append(schema)
        if self.structured_bind_error is not None:
            raise self.structured_bind_error
        parent = self

        class _StructuredRunnable:
            def invoke(self, input: Any, config: Any = None) -> Any:
                _ = (input, config)
                if parent.structured_error is not None:
                    raise parent.structured_error
                return parent.structured_response

            async def ainvoke(self, input: Any, config: Any = None) -> Any:
                _ = (input, config)
                if parent.structured_error is not None:
                    raise parent.structured_error
                return parent.structured_response

        return _StructuredRunnable()


__all__ = [
    "AlwaysToolCallChatModel",
    "FailingToolError",
    "FinishReason",
    "ScriptedChatModel",
    "SlowSyncTool",
    "StructuredScriptedModel",
    "cast_message",
    "make_ai_message",
]
