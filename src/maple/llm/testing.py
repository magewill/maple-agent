from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from typing import Any, Literal, cast, override

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import BaseModel, ConfigDict, Field

from .errors import LLMValidationError

FinishReason = Literal["stop", "tool_calls", "length", "content_filter"]
ToolCallArgs = Mapping[str, Any] | BaseModel | None
ToolCallSpec = (
    Mapping[str, Any] | tuple[str, ToolCallArgs] | tuple[str, ToolCallArgs, str | None]
)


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


def _validate_non_empty_text(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LLMValidationError(f"工具调用 {label} 不能为空白")
    return value


def _normalize_tool_args(args: object) -> dict[str, Any]:
    if args is None:
        return {}
    if isinstance(args, BaseModel):
        return args.model_dump()
    if isinstance(args, Mapping):
        return dict(args)
    raise LLMValidationError("工具调用 args 必须为映射、BaseModel 或 None")


def _resolve_call_id(raw_id: object, default_id: str) -> str:
    if raw_id is None:
        return default_id
    if not isinstance(raw_id, str):
        raise LLMValidationError("工具调用 id 必须为字符串")
    return raw_id if raw_id.strip() else default_id


def _extract_tool_call_spec(
    item: object, default_id: str
) -> tuple[object, object, str]:
    if isinstance(item, Mapping):
        return (
            item.get("name"),
            item.get("args", {}),
            _resolve_call_id(item.get("id", item.get("call_id")), default_id),
        )
    if isinstance(item, (list, tuple)) and len(item) in (2, 3):
        raw_id = item[2] if len(item) == 3 else None
        return (
            item[0],
            item[1],
            _resolve_call_id(raw_id, default_id),
        )
    raise LLMValidationError("不支持的工具调用项格式")


def make_tool_call_message(
    name: str,
    args: ToolCallArgs = None,
    call_id: str = "call_1",
    *,
    content: str = "",
    usage: tuple[int, int] | None = None,
    finish_reason: FinishReason | None = "tool_calls",
    model_name: str | None = "fake-model",
) -> AIMessage:
    """构造包含单个工具调用的脚本化 AIMessage。

    `name`/`call_id` 必须为非空白字符串；`args` 支持映射、Pydantic `BaseModel`
    或 `None`（归一化为 `{}`），其他类型抛 `LLMValidationError`。
    """
    normalized_name = _validate_non_empty_text(name, label="name")
    normalized_id = _validate_non_empty_text(call_id, label="call_id")
    return make_ai_message(
        content,
        tool_calls=[
            {
                "name": normalized_name,
                "args": _normalize_tool_args(args),
                "id": normalized_id,
            }
        ],
        usage=usage,
        finish_reason=finish_reason,
        model_name=model_name,
    )


def make_tool_calls_message(
    calls: Sequence[ToolCallSpec],
    content: str = "",
    *,
    usage: tuple[int, int] | None = None,
    finish_reason: FinishReason | None = "tool_calls",
    model_name: str | None = "fake-model",
) -> AIMessage:
    """构造包含多个工具调用的脚本化 AIMessage。

    每个调用项支持映射（`name`/`args`/`id` 或 `call_id`）、
    二元组 `(name, args)` 或三元组 `(name, args, call_id)`；
    缺失或空白的 `id`/`call_id` 自动回退为 `call_<序号>`。
    `name`、`id` 与 `args` 非法时抛 `LLMValidationError`。
    """
    if isinstance(calls, (str, bytes)) or not isinstance(calls, Sequence):
        raise LLMValidationError("calls 必须是工具调用项序列")
    if not calls:
        raise LLMValidationError("calls 不能为空")
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(calls):
        default_id = f"call_{index + 1}"
        raw_name, raw_args, call_id = _extract_tool_call_spec(item, default_id)
        name = _validate_non_empty_text(raw_name, label="name")
        normalized.append(
            {
                "name": name,
                "args": _normalize_tool_args(raw_args),
                "id": call_id,
            }
        )
    return make_ai_message(
        content,
        tool_calls=normalized,
        usage=usage,
        finish_reason=finish_reason,
        model_name=model_name,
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
    @override
    def _llm_type(self) -> str:
        return "scripted-chat-model"

    @override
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

    @override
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

    @override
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

    @override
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

    @override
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
    content = (
        message.content if isinstance(message.content, str) else str(message.content)
    )
    parts: list[AIMessageChunk] = []
    if content:
        size = max(1, chunk_size)
        for start in range(0, len(content), size):
            parts.append(AIMessageChunk(content=""))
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
    @override
    def _llm_type(self) -> str:
        return "always-tool-call-chat-model"

    @override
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

    @override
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
    "ToolCallArgs",
    "ToolCallSpec",
    "cast_message",
    "make_ai_message",
    "make_tool_call_message",
    "make_tool_calls_message",
]
