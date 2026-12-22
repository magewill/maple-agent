from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, cast

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    messages_from_dict,
    messages_to_dict,
)
from pydantic import BaseModel

from .contracts import ChatRequest, TokenUsage, ToolCallRecord
from .errors import LLMErrorCategory, LLMValidationError
from .redaction import redact_text


def to_langchain_messages(request: ChatRequest) -> list[BaseMessage]:
    """将 Pydantic 对话契约转换为 LangChain 消息列表。"""
    messages: list[BaseMessage] = []
    if request.system_prompt is not None:
        messages.append(SystemMessage(content=request.system_prompt))
    for message in request.history:
        match message.role:
            case "user":
                messages.append(HumanMessage(content=message.content))
            case "assistant":
                messages.append(AIMessage(content=message.content))
            case "system":
                messages.append(SystemMessage(content=message.content))
    messages.append(HumanMessage(content=request.prompt))
    return messages


def messages_to_trace(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """将 LangChain 消息列表转换为可记录到追踪系统的结构。"""
    return [message_to_trace(message) for message in messages]


def message_to_trace(message: BaseMessage) -> dict[str, Any]:
    """将单条 LangChain 消息转换为可记录到追踪系统的结构。"""
    if isinstance(message, HumanMessage):
        role = "user"
    elif isinstance(message, AIMessage):
        role = "assistant"
    elif isinstance(message, SystemMessage):
        role = "system"
    elif isinstance(message, ToolMessage):
        role = "tool"
    else:
        role = message.type
    data: dict[str, Any] = {"role": role, "content": message.content}
    if message.name:
        data["name"] = message.name
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        data["tool_calls"] = tool_calls
    tool_call_id = getattr(message, "tool_call_id", None)
    if tool_call_id:
        data["tool_call_id"] = tool_call_id
    return data


def content_to_text(content: object) -> str:
    """将模型消息 content 统一提取为纯文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in cast(list[object], content):
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                block = cast(dict[str, object], item)
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        if parts:
            return "".join(parts)
    return str(cast(object, content))


def trace_output(value: object) -> object:
    """将结构化输出模型转换为可记录到追踪系统的结构。"""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return value


def usage_from_metadata(metadata: object) -> TokenUsage | None:
    """从 usage_metadata 提取 TokenUsage；缺字段保持 None，不伪造数值。"""
    if not isinstance(metadata, dict):
        return None
    values = cast(dict[str, object], metadata)

    def _pick(key: str) -> int | None:
        value = values.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        return None

    input_tokens = _pick("input_tokens")
    output_tokens = _pick("output_tokens")
    total_tokens = _pick("total_tokens")
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def usage_from_message(message: BaseMessage) -> TokenUsage | None:
    """提取单条消息的用量元数据。"""
    return usage_from_metadata(getattr(message, "usage_metadata", None))


def sum_usage(messages: Sequence[BaseMessage]) -> TokenUsage | None:
    """聚合多条消息的用量；无任何用量元数据时返回 None。"""
    inputs: list[int] = []
    outputs: list[int] = []
    totals: list[int] = []
    for message in messages:
        usage = usage_from_message(message)
        if usage is None:
            continue
        if usage.input_tokens is not None:
            inputs.append(usage.input_tokens)
        if usage.output_tokens is not None:
            outputs.append(usage.output_tokens)
        if usage.total_tokens is not None:
            totals.append(usage.total_tokens)
    if not inputs and not outputs and not totals:
        return None
    return TokenUsage(
        input_tokens=sum(inputs) if inputs else None,
        output_tokens=sum(outputs) if outputs else None,
        total_tokens=sum(totals) if totals else None,
    )


def extract_finish_reason(message: BaseMessage | None) -> str | None:
    """从消息响应元数据提取结束原因。"""
    if message is None:
        return None
    metadata = getattr(message, "response_metadata", None)
    if not isinstance(metadata, dict):
        return None
    values = cast(dict[str, object], metadata)
    for key in ("finish_reason", "stop_reason"):
        value = values.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def extract_model_name(message: BaseMessage | None) -> str | None:
    """从消息响应元数据提取模型名称（如提供方返回）。"""
    if message is None:
        return None
    metadata = getattr(message, "response_metadata", None)
    if not isinstance(metadata, dict):
        return None
    values = cast(dict[str, object], metadata)
    for key in ("model_name", "model"):
        value = values.get(key)
        if isinstance(value, str) and value:
            return value
    return None


SUMMARY_MAX_LENGTH = 200


def summarize_text(text: str, limit: int = SUMMARY_MAX_LENGTH) -> str:
    """折叠空白并截断为安全摘要。"""
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: max(0, limit - 3)] + "..."


def summarize_arguments(arguments: object, limit: int = SUMMARY_MAX_LENGTH) -> str:
    """将工具参数序列化为可安全截断的摘要文本。"""
    try:
        payload = json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        payload = str(arguments)
    return summarize_text(redact_text(payload), limit)


def serialize_messages(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """将 LangChain 消息序列化为可持久化的字典负载。"""
    return cast(list[dict[str, Any]], messages_to_dict(list(messages)))


def deserialize_messages(data: Sequence[dict[str, Any]]) -> list[BaseMessage]:
    """从持久化字典负载恢复 LangChain 消息。"""
    return list(messages_from_dict(list(data)))


def trim_history(messages: Sequence[BaseMessage], max_messages: int) -> list[BaseMessage]:
    """按消息/工具调用组原子块裁剪最旧历史并保留当前轮与工具配对。"""
    if max_messages < 1:
        raise LLMValidationError("max_messages 必须大于等于 1")
    all_messages = list(messages)
    if not all_messages:
        return []

    blocks: list[list[BaseMessage]] = []
    index = 0
    while index < len(all_messages):
        message = all_messages[index]
        if isinstance(message, AIMessage) and message.tool_calls:
            call_ids = {
                str(call.get("id"))
                for call in message.tool_calls
                if call.get("id") is not None
            }
            block: list[BaseMessage] = [message]
            index += 1
            while (
                index < len(all_messages)
                and isinstance(all_messages[index], ToolMessage)
                and cast(ToolMessage, all_messages[index]).tool_call_id in call_ids
            ):
                block.append(all_messages[index])
                index += 1
            blocks.append(block)
        else:
            blocks.append([message])
            index += 1

    current_turn_index = -1
    for block_index, block in enumerate(blocks):
        if any(isinstance(item, HumanMessage) for item in block):
            current_turn_index = block_index
    if current_turn_index == -1:
        current_turn_index = len(blocks) - 1

    kept_current = blocks[current_turn_index:]
    kept_older: list[list[BaseMessage]] = []
    used = sum(len(block) for block in kept_current)
    for block_index in range(current_turn_index - 1, -1, -1):
        block = blocks[block_index]
        if used + len(block) > max_messages:
            break
        kept_older.append(block)
        used += len(block)
    kept_older.reverse()
    trimmed = [message for block in kept_older for message in block] + [
        message for block in kept_current for message in block
    ]

    while trimmed and isinstance(trimmed[0], ToolMessage):
        trimmed.pop(0)
    return trimmed


def _error_category_from_tool_message(message: ToolMessage) -> LLMErrorCategory:
    artifact = getattr(message, "artifact", None)
    if isinstance(artifact, dict):
        raw = cast(dict[str, object], artifact).get("error_category")
        if isinstance(raw, LLMErrorCategory):
            return raw
        if isinstance(raw, str):
            try:
                return LLMErrorCategory(raw)
            except ValueError:
                pass
    return LLMErrorCategory.TOOL


def extract_tool_call_records(
    messages: Sequence[BaseMessage],
    *,
    rejected_call_ids: frozenset[str] | None = None,
    exclude_tool_names: frozenset[str] | None = None,
) -> list[ToolCallRecord]:
    """从本次运行生成的消息中提取有序工具调用记录。"""
    rejected = rejected_call_ids or frozenset()
    excluded = exclude_tool_names or frozenset()
    records: list[ToolCallRecord] = []
    positions: dict[str, int] = {}

    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                name = str(call.get("name", ""))
                call_id = str(call.get("id", ""))
                if not name or not call_id or name in excluded:
                    continue
                if call_id in positions:
                    continue
                record = ToolCallRecord(
                    tool_name=name,
                    tool_call_id=call_id,
                    arguments_summary=summarize_arguments(call.get("args", {})),
                    status="pending_approval",
                )
                positions[call_id] = len(records)
                records.append(record)
        elif isinstance(message, ToolMessage):
            call_id = message.tool_call_id
            if call_id not in positions:
                continue
            if message.name and message.name in excluded:
                continue
            status = "success"
            error_category: LLMErrorCategory | None = None
            if getattr(message, "status", None) == "error":
                status = "error"
                error_category = _error_category_from_tool_message(message)
            if call_id in rejected:
                status = "rejected"
                error_category = LLMErrorCategory.APPROVAL
            content_text = content_to_text(message.content)
            record = records[positions[call_id]]
            duration_ms: float | None = None
            artifact = getattr(message, "artifact", None)
            if isinstance(artifact, dict):
                raw_duration = cast(dict[str, object], artifact).get("duration_ms")
                if isinstance(raw_duration, (int, float)) and not isinstance(
                    raw_duration, bool
                ) and raw_duration >= 0:
                    duration_ms = float(raw_duration)
            records[positions[call_id]] = record.model_copy(
                update={
                    "status": status,
                    "result_summary": summarize_text(redact_text(content_text)),
                    "error_category": error_category,
                    "duration_ms": duration_ms,
                }
            )
    return records
