from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field, SecretStr

from . import tracing as tracing_module
from .agent import AgentService
from .client import LLMClient
from .config import LLMSettings, load_settings
from .contracts import (
    AgentCompletedEvent,
    AgentConformanceCheckResult,
    AgentConformanceReport,
    ApprovalDecision,
    ApprovalRequiredEvent,
    ChatCompletedEvent,
    ChatRequest,
    ProviderCapabilities,
    TextDeltaEvent,
    ToolPolicy,
)
from .errors import (
    LLMAgentLimitError,
    LLMErrorCategory,
    LLMToolPermissionError,
    LLMUnsupportedProviderError,
)
from .factory import create_builtin_provider_registry
from .session import InMemorySessionStore
from .testing import AlwaysToolCallChatModel
from .tools.registry import ToolRegistry, declare_tool

_SYSTEM_PROMPT = "You are a conformance probe. Follow the instructions exactly."
_SECRET_PROBE = "conformance-secret-internal-detail token=probe"
_READ_SCOPE = "conformance:read"
_WRITE_SCOPE = "conformance:write"


class ConformanceAnswer(BaseModel):
    """一致性检查探针结构化输出模式。"""

    answer: str = Field(min_length=1, description="简短回答")
    confident: bool = Field(description="是否确定")


@dataclass(frozen=True)
class _RunContext:
    model: BaseChatModel | None
    capabilities: ProviderCapabilities | None
    resolution_error: str | None = None


class _ModelInputRecorder(BaseCallbackHandler):
    """记录模型调用时接收到的消息，用于验证会话记忆与隔离。"""

    def __init__(self) -> None:
        self.inputs: list[list[Any]] = []

    def on_chat_model_start(
        self, serialized: Any, messages: Any, **kwargs: Any
    ) -> None:
        _ = (serialized, kwargs)
        flattened: list[Any] = []
        for batch in messages:
            if isinstance(batch, (list, tuple)):
                flattened.extend(batch)
            else:
                flattened.append(batch)
        self.inputs.append(flattened)


def _make_read_tool() -> BaseTool:
    @tool
    def conformance_read(key: str) -> str:
        """Read-only conformance probe tool."""
        return f"conformance-read:{key}"

    return declare_tool(
        conformance_read,
        side_effect=False,
        required_scopes=(_READ_SCOPE,),
    )


def _make_write_tool(calls: list[str]) -> BaseTool:
    @tool
    def conformance_write(key: str) -> str:
        """Side-effect conformance probe tool requiring approval."""
        calls.append(key)
        return f"conformance-write:{key}"

    return declare_tool(
        conformance_write,
        side_effect=True,
        required_scopes=(_WRITE_SCOPE,),
    )


def _make_failing_tool() -> BaseTool:
    @tool
    def conformance_fail(key: str) -> str:
        """Failing conformance probe tool."""
        _ = key
        raise RuntimeError(_SECRET_PROBE)

    return declare_tool(
        conformance_fail,
        side_effect=False,
        required_scopes=(_READ_SCOPE,),
    )


def _make_slow_tool() -> BaseTool:
    @tool
    def conformance_slow(seconds: float) -> str:
        """Slow conformance probe tool."""
        time.sleep(seconds)
        return "conformance-slow-done"

    return declare_tool(
        conformance_slow,
        side_effect=False,
        required_scopes=(_READ_SCOPE,),
    )


def _messages_text(messages: list[Any]) -> str:
    return "\n".join(str(getattr(message, "content", message)) for message in messages)


class AgentConformanceRunner:
    """框架通用 Agent 能力验证器：执行检查并返回结构化报告。"""

    def __init__(
        self,
        *,
        llm: BaseChatModel | None = None,
        settings: LLMSettings | None = None,
    ) -> None:
        self._llm = llm
        self._settings = settings

    @staticmethod
    def _safe_error(exc: Exception) -> str:
        raw = str(exc).strip() or type(exc).__name__
        redacted = str(tracing_module.redact_trace_value(raw))
        if len(redacted) > 400:
            redacted = redacted[:400] + "..."
        return redacted or type(exc).__name__

    @staticmethod
    def _require_model(context: _RunContext) -> BaseChatModel:
        if context.model is None:
            detail = context.resolution_error or "未提供可用模型"
            raise AssertionError(f"模型不可用: {detail}")
        return context.model

    def _metadata(
        self, model: BaseChatModel | None = None
    ) -> tuple[str | None, str | None]:
        if self._settings is not None:
            return self._settings.model, self._settings.provider
        source = self._llm if self._llm is not None else model
        if source is None:
            return None, None
        raw_model = getattr(source, "model_name", None) or getattr(
            source, "model", None
        )
        model_name = (
            str(raw_model) if raw_model is not None else type(source).__name__
        )
        raw_provider = getattr(source, "provider", None)
        provider = str(raw_provider) if raw_provider is not None else None
        return model_name, provider

    def _resolve_model(
        self,
    ) -> tuple[BaseChatModel, ProviderCapabilities | None, str | None, str | None]:
        if self._llm is not None:
            model_name, provider = self._metadata()
            return self._llm, None, model_name, provider
        settings = self._settings or load_settings()
        registry = create_builtin_provider_registry()
        adapter = registry.get_adapter(settings.provider)
        capabilities = adapter.capabilities
        if not capabilities.supported:
            available = ", ".join(registry.supported_ids()) or "无"
            reason = capabilities.reason or "未说明原因"
            raise LLMUnsupportedProviderError(
                f"模型提供方 {settings.provider} 当前不受支持: {reason}；"
                f"可用提供方: {available}",
                context={"provider_id": settings.provider},
            )
        model = registry.create_model(settings)
        return model, capabilities, settings.model, settings.provider

    def _check_plan(
        self, context: _RunContext
    ) -> list[tuple[str, Callable[[], str]]]:
        return [
            ("llm_client_chat", lambda: self._check_llm_chat(context)),
            ("llm_client_async_chat", lambda: self._check_llm_async_chat(context)),
            ("llm_client_stream_chat", lambda: self._check_llm_stream_chat(context)),
            (
                "llm_client_structured_output",
                lambda: self._check_llm_structured_output(context),
            ),
            (
                "llm_client_unsupported_provider",
                lambda: self._check_llm_unsupported_provider(context),
            ),
            (
                "agent_tool_read_only_invocation",
                lambda: self._check_agent_tool_invocation(context),
            ),
            (
                "agent_tool_policy_narrowing",
                lambda: self._check_agent_tool_policy(context),
            ),
            (
                "agent_tool_error_redaction",
                lambda: self._check_agent_tool_error_redaction(context),
            ),
            (
                "agent_tool_validation_failure",
                lambda: self._check_agent_tool_validation_failure(context),
            ),
            (
                "agent_tool_timeout_retryable",
                lambda: self._check_agent_tool_timeout(context),
            ),
            (
                "agent_approval_reject",
                lambda: self._check_agent_approval_reject(context),
            ),
            (
                "agent_approval_approve_once",
                lambda: self._check_agent_approval_approve_once(context),
            ),
            (
                "agent_approval_stream_interrupt_resume",
                lambda: self._check_agent_approval_stream(context),
            ),
            ("agent_stream_events", lambda: self._check_agent_stream_events(context)),
            (
                "agent_structured_output",
                lambda: self._check_agent_structured_output(context),
            ),
            ("agent_session_memory", lambda: self._check_agent_session_memory(context)),
            (
                "agent_session_isolation",
                lambda: self._check_agent_session_isolation(context),
            ),
            (
                "agent_max_iterations_limit",
                lambda: self._check_agent_max_iterations(context),
            ),
            (
                "tracing_callbacks_and_span",
                lambda: self._check_tracing_callbacks_and_span(context),
            ),
            ("tracing_redaction", lambda: self._check_tracing_redaction(context)),
        ]

    def run(self) -> AgentConformanceReport:
        """执行全部通用一致性检查并返回报告；单项失败不影响后续检查。"""
        fallback_model, fallback_provider = self._metadata()
        model_name = fallback_model
        provider = fallback_provider
        model: BaseChatModel | None = None
        capabilities: ProviderCapabilities | None = None
        resolution_error: str | None = None
        try:
            resolved_model, capabilities, resolved_name, resolved_provider = (
                self._resolve_model()
            )
            model = resolved_model
            if resolved_name is not None:
                model_name = resolved_name
            if resolved_provider is not None:
                provider = resolved_provider
        except Exception as exc:  # noqa: BLE001 验证器统一收集失败结果
            resolution_error = self._safe_error(exc)
        context = _RunContext(
            model=model,
            capabilities=capabilities,
            resolution_error=resolution_error,
        )
        results: list[AgentConformanceCheckResult] = []
        for name, check in self._check_plan(context):
            try:
                message = check()
            except Exception as exc:  # noqa: BLE001 单项失败隔离到报告中
                results.append(
                    AgentConformanceCheckResult(
                        name=name,
                        passed=False,
                        message=self._safe_error(exc),
                    )
                )
            else:
                normalized = message.strip() if message else ""
                results.append(
                    AgentConformanceCheckResult(
                        name=name,
                        passed=True,
                        message=normalized or "通过",
                    )
                )
        return AgentConformanceReport(
            model=model_name,
            provider=provider,
            results=results,
        )

    def _client(self, context: _RunContext) -> LLMClient:
        return LLMClient(
            llm=self._require_model(context),
            capabilities=context.capabilities,
            enable_tracing=False,
        )

    def _agent(
        self,
        context: _RunContext,
        *,
        tools: list[BaseTool] | None = None,
        tool_policy: ToolPolicy | None = None,
        response_model: type[BaseModel] | None = None,
        session_store: InMemorySessionStore | None = None,
        callbacks: list[BaseCallbackHandler] | None = None,
        max_iterations: int | None = None,
        llm: BaseChatModel | None = None,
    ) -> AgentService:
        active_model = llm if llm is not None else self._require_model(context)
        capabilities = None if llm is not None else context.capabilities
        return AgentService(
            system_prompt=_SYSTEM_PROMPT,
            tools=tools,
            llm=active_model,
            capabilities=capabilities,
            tool_policy=tool_policy,
            response_model=response_model,
            session_store=session_store,
            callbacks=callbacks,
            max_iterations=max_iterations,
            enable_tracing=False,
        )

    def _check_llm_chat(self, context: _RunContext) -> str:
        response = self._client(context).chat(
            ChatRequest(prompt="Conformance check: reply with the single word OK.")
        )
        if not response.content.strip():
            raise AssertionError("基础对话返回空内容")
        return "基础对话返回有效内容"

    def _check_llm_async_chat(self, context: _RunContext) -> str:
        client = self._client(context)
        response = asyncio.run(
            client.achat(
                ChatRequest(prompt="Conformance check: reply with the single word OK.")
            )
        )
        if not response.content.strip():
            raise AssertionError("异步对话返回空内容")
        return "异步对话返回有效内容"

    def _check_llm_stream_chat(self, context: _RunContext) -> str:
        events = list(
            self._client(context).stream_chat(
                ChatRequest(prompt="Conformance check: reply with one short sentence.")
            )
        )
        if not events or not isinstance(events[-1], ChatCompletedEvent):
            raise AssertionError("流式对话缺少完成事件")
        deltas = [event.text for event in events if isinstance(event, TextDeltaEvent)]
        if not deltas:
            raise AssertionError("流式对话未产生文本增量事件")
        completed = events[-1].response
        if not completed.content.strip():
            raise AssertionError("流式对话完成事件内容为空")
        if "".join(deltas) != completed.content:
            raise AssertionError("流式文本增量与完成事件内容不一致")
        return "流式对话事件序列完整"

    def _check_llm_structured_output(self, context: _RunContext) -> str:
        result = self._client(context).chat_structured(
            ChatRequest(
                prompt="Conformance check: return answer='ok' and confident=true."
            ),
            ConformanceAnswer,
        )
        if not isinstance(result, ConformanceAnswer):
            raise AssertionError("结构化输出类型不符合模式")
        return "结构化输出校验通过"

    def _check_llm_unsupported_provider(self, context: _RunContext) -> str:
        _ = context
        settings = LLMSettings(
            provider="gemini",
            model="conformance-model",
            base_url="https://example.invalid/v1",
            api_key=SecretStr("conformance-secret"),
        )
        try:
            LLMClient(settings=settings, enable_tracing=False).chat(
                ChatRequest(prompt="Conformance check: unsupported provider.")
            )
        except LLMUnsupportedProviderError:
            return "不受支持提供方快速失败"
        raise AssertionError("不受支持提供方未快速失败")

    def _check_agent_tool_invocation(self, context: _RunContext) -> str:
        tool = _make_read_tool()
        service = self._agent(
            context,
            tools=[tool],
            tool_policy=ToolPolicy(granted_scopes=frozenset({_READ_SCOPE})),
        )
        response = service.run(
            ChatRequest(
                prompt=(
                    "Call the tool conformance_read exactly once with key='probe', "
                    "then reply with a short confirmation."
                )
            )
        )
        if response.status != "completed":
            raise AssertionError(f"只读工具运行未正常完成: {response.status}")
        records = [
            record
            for record in response.tool_calls
            if record.tool_name == "conformance_read"
        ]
        if not records:
            raise AssertionError("缺少 conformance_read 工具调用记录")
        record = records[0]
        if record.status != "success":
            raise AssertionError(f"只读工具调用未成功: {record.status}")
        if record.result_summary is None or "conformance-read:" not in record.result_summary:
            raise AssertionError("只读工具结果未正确记录")
        return "只读工具调用与记录通过"

    def _check_agent_tool_policy(self, context: _RunContext) -> str:
        _ = context
        read_tool = _make_read_tool()
        write_calls: list[str] = []
        write_tool = _make_write_tool(write_calls)
        registry = ToolRegistry(
            [read_tool, write_tool],
            policy=ToolPolicy(granted_scopes=frozenset({_READ_SCOPE})),
        )
        if [tool.name for tool in registry.tools] != ["conformance_read"]:
            raise AssertionError("授权范围未收窄可用工具集合")
        try:
            registry.invoke("conformance_write", {"key": "x"})
        except LLMToolPermissionError:
            pass
        else:
            raise AssertionError("超出授权范围的副作用工具未被拒绝")
        if write_calls:
            raise AssertionError("被拒绝的副作用工具被执行")

        denied_registry = ToolRegistry(
            [read_tool],
            policy=ToolPolicy(
                granted_scopes=frozenset({_READ_SCOPE}),
                denied_tools=frozenset({"conformance_read"}),
            ),
        )
        if denied_registry.tools:
            raise AssertionError("denied_tools 未收窄可用工具集合")
        try:
            denied_registry.invoke("conformance_read", {"key": "x"})
        except LLMToolPermissionError:
            pass
        else:
            raise AssertionError("denied_tools 中的工具未被拒绝")
        return "工具策略收窄验证通过"

    def _check_agent_tool_error_redaction(self, context: _RunContext) -> str:
        _ = context
        registry = ToolRegistry(
            [_make_failing_tool()],
            policy=ToolPolicy(granted_scopes=frozenset({_READ_SCOPE})),
        )
        result = registry.invoke("conformance_fail", {"key": "probe"})
        if not result.is_error or result.error_category is not LLMErrorCategory.TOOL:
            raise AssertionError("工具异常未归类为 tool 错误")
        if (
            "conformance-secret-internal-detail" in result.content
            or "token=probe" in result.content
        ):
            raise AssertionError("工具异常结果未脱敏")
        return "工具异常脱敏验证通过"

    def _check_agent_tool_validation_failure(self, context: _RunContext) -> str:
        _ = context
        registry = ToolRegistry(
            [_make_read_tool()],
            policy=ToolPolicy(granted_scopes=frozenset({_READ_SCOPE})),
        )
        result = registry.invoke("conformance_read", {})
        if (
            not result.is_error
            or result.error_category is not LLMErrorCategory.VALIDATION
        ):
            raise AssertionError("工具参数校验失败未归类为 validation 错误")
        return "工具参数校验失败验证通过"

    def _check_agent_tool_timeout(self, context: _RunContext) -> str:
        _ = context
        registry = ToolRegistry(
            [_make_slow_tool()],
            default_timeout_seconds=0.02,
            policy=ToolPolicy(granted_scopes=frozenset({_READ_SCOPE})),
        )
        result = registry.invoke("conformance_slow", {"seconds": 0.15})
        if not result.is_error or result.error_category is not LLMErrorCategory.TIMEOUT:
            raise AssertionError("工具超时未归类为 timeout 错误")
        if not result.retryable:
            raise AssertionError("工具超时结果未标记 retryable")
        return "工具超时可重试标记验证通过"

    def _check_agent_approval_reject(self, context: _RunContext) -> str:
        calls: list[str] = []
        tool = _make_write_tool(calls)
        service = self._agent(
            context,
            tools=[tool],
            tool_policy=ToolPolicy(granted_scopes=frozenset({_WRITE_SCOPE})),
        )
        session_id = "conformance-approval-reject"
        response = service.run(
            ChatRequest(
                prompt=(
                    "Call the tool conformance_write exactly once with key='reject-probe'. "
                    "After the tool decision, reply with a short final answer."
                )
            ),
            session_id=session_id,
        )
        if response.status != "awaiting_approval":
            raise AssertionError("副作用工具未触发审批中断")
        resumed = service.decide(
            session_id,
            response,
            approve=False,
            reason="conformance reject",
        )
        if resumed.status != "completed":
            raise AssertionError("审批拒绝后运行未完成")
        if calls:
            raise AssertionError("审批拒绝后副作用工具仍被执行")
        if not any(
            record.status == "rejected"
            and record.error_category is LLMErrorCategory.APPROVAL
            for record in resumed.tool_calls
        ):
            raise AssertionError("审批拒绝未记录为 rejected/approval")
        return "统一拒绝审批验证通过"

    def _check_agent_approval_approve_once(self, context: _RunContext) -> str:
        calls: list[str] = []
        tool = _make_write_tool(calls)
        service = self._agent(
            context,
            tools=[tool],
            tool_policy=ToolPolicy(granted_scopes=frozenset({_WRITE_SCOPE})),
        )
        session_id = "conformance-approval-approve"
        response = service.run(
            ChatRequest(
                prompt=(
                    "Call the tool conformance_write exactly once with key='approve-probe'. "
                    "After the tool decision, reply with a short final answer."
                )
            ),
            session_id=session_id,
        )
        if response.status != "awaiting_approval":
            raise AssertionError("副作用工具未触发审批中断")
        resumed = service.decide(session_id, response, approve=True)
        if resumed.status != "completed":
            raise AssertionError("审批批准后运行未完成")
        if calls != ["approve-probe"]:
            raise AssertionError(f"审批批准后副作用执行次数异常: {calls}")
        if not any(
            record.status == "success" for record in resumed.tool_calls
        ):
            raise AssertionError("审批批准后工具记录未标记成功")
        return "统一批准且仅执行一次验证通过"

    def _check_agent_approval_stream(self, context: _RunContext) -> str:
        calls: list[str] = []
        tool = _make_write_tool(calls)
        service = self._agent(
            context,
            tools=[tool],
            tool_policy=ToolPolicy(granted_scopes=frozenset({_WRITE_SCOPE})),
        )
        session_id = "conformance-approval-stream"
        events = list(
            service.stream(
                ChatRequest(
                    prompt=(
                        "Call the tool conformance_write exactly once with key='stream-probe'. "
                        "After the tool decision, reply with a short final answer."
                    )
                ),
                session_id=session_id,
            )
        )
        if not events or not isinstance(events[-1], ApprovalRequiredEvent):
            raise AssertionError("流式审批未以审批中断事件结束")
        if any(isinstance(event, AgentCompletedEvent) for event in events):
            raise AssertionError("流式审批中断时不应输出完成事件")
        pending = events[-1].pending_approvals
        if not pending or calls:
            raise AssertionError("流式审批中断状态异常")
        resumed = service.resume(
            session_id,
            ApprovalDecision.for_pending(pending, approve=True),
        )
        if resumed.status != "completed":
            raise AssertionError("流式审批恢复后运行未完成")
        if calls != ["stream-probe"]:
            raise AssertionError(f"流式审批恢复后副作用执行次数异常: {calls}")
        return "流式审批中断与恢复验证通过"

    def _check_agent_stream_events(self, context: _RunContext) -> str:
        service = self._agent(context)
        events = list(
            service.stream(
                ChatRequest(prompt="Conformance check: reply with one short sentence.")
            )
        )
        if not events or not isinstance(events[-1], AgentCompletedEvent):
            raise AssertionError("Agent 流式运行缺少完成事件")
        deltas = [
            event.text for event in events if isinstance(event, TextDeltaEvent)
        ]
        if not deltas:
            raise AssertionError("Agent 流式运行未产生文本增量事件")
        completed = events[-1].response
        if not completed.content.strip():
            raise AssertionError("Agent 流式完成事件内容为空")
        if "".join(deltas) != completed.content:
            raise AssertionError("Agent 流式文本增量与完成事件内容不一致")
        return "Agent 流式事件序列与完成事件验证通过"

    def _check_agent_structured_output(self, context: _RunContext) -> str:
        service = self._agent(context, response_model=ConformanceAnswer)
        response = service.run(
            ChatRequest(
                prompt="Conformance check: return structured answer='ok' and confident=true."
            )
        )
        if response.status != "completed":
            raise AssertionError(f"结构化 Agent 运行未完成: {response.status}")
        if not isinstance(response.structured_output, ConformanceAnswer):
            raise AssertionError("Agent 结构化输出校验失败")
        return "Agent 结构化输出校验通过"

    def _check_agent_session_memory(self, context: _RunContext) -> str:
        store = InMemorySessionStore()
        recorder = _ModelInputRecorder()
        service = self._agent(
            context,
            session_store=store,
            callbacks=[recorder],
        )
        first_prompt = "conformance-memory-first-token"
        second_prompt = "conformance-memory-second-token"
        first = service.run(
            ChatRequest(
                prompt=f"Remember this token: {first_prompt}. Reply briefly."
            ),
            session_id="conformance-memory",
        )
        if first.status != "completed":
            raise AssertionError("同会话首轮运行未完成")
        second = service.run(
            ChatRequest(prompt=f"Continue conversation. {second_prompt}"),
            session_id="conformance-memory",
        )
        if second.status != "completed":
            raise AssertionError("同会话次轮运行未完成")
        if len(recorder.inputs) < 2:
            raise AssertionError("未捕获到次轮模型输入")
        second_input = _messages_text(recorder.inputs[-1])
        if first_prompt not in second_input or second_prompt not in second_input:
            raise AssertionError("同会话次轮输入未包含首轮历史与当前输入")
        state = store.load("conformance-memory")
        if state is None or not state.messages:
            raise AssertionError("同会话历史未保存在会话存储中")
        return "同会话记忆验证通过"

    def _check_agent_session_isolation(self, context: _RunContext) -> str:
        recorder = _ModelInputRecorder()
        service = self._agent(
            context,
            session_store=InMemorySessionStore(),
            callbacks=[recorder],
        )
        secret_prompt = "conformance-isolation-secret-alpha"
        service.run(
            ChatRequest(prompt=secret_prompt),
            session_id="conformance-isolation-a",
        )
        other_prompt = "conformance-isolation-visible-beta"
        service.run(
            ChatRequest(prompt=other_prompt),
            session_id="conformance-isolation-b",
        )
        if len(recorder.inputs) < 2:
            raise AssertionError("未捕获到跨会话模型输入")
        second_input = _messages_text(recorder.inputs[-1])
        if secret_prompt in second_input:
            raise AssertionError("跨会话输入泄漏了其他会话历史")
        if other_prompt not in second_input:
            raise AssertionError("跨会话输入缺少当前会话输入")
        return "跨会话隔离验证通过"

    def _check_agent_max_iterations(self, context: _RunContext) -> str:
        _ = context
        tool = _make_read_tool()
        model = AlwaysToolCallChatModel(
            tool_name="conformance_read",
            tool_args={"key": "loop"},
            call_id_prefix="conformance",
        )
        service = self._agent(
            _RunContext(model=None, capabilities=None),
            tools=[tool],
            tool_policy=ToolPolicy(granted_scopes=frozenset({_READ_SCOPE})),
            max_iterations=1,
            llm=model,
        )
        try:
            service.run(ChatRequest(prompt="loop"))
        except LLMAgentLimitError:
            return "达到迭代上限时以类型化错误终止"
        raise AssertionError("达到迭代上限未抛出 LLMAgentLimitError")

    def _check_tracing_callbacks_and_span(self, context: _RunContext) -> str:
        _ = context
        if not tracing_module.is_tracing_enabled():
            if tracing_module.build_callbacks([]):
                raise AssertionError("追踪未启用时回调未降级为空操作")
            with tracing_module.trace(
                "conformance_tracing_noop", input={"probe": "noop"}
            ) as observation:
                if observation is not None:
                    raise AssertionError("追踪未启用时 span 未降级为空操作")
            return "跳过：未配置 Langfuse 凭据，追踪降级为空操作"
        callbacks = tracing_module.build_callbacks([])
        if not callbacks:
            raise AssertionError("追踪已启用但未创建 Langfuse 回调")
        with tracing_module.trace(
            "conformance_tracing_probe",
            input={"token": "conformance-secret-token"},
        ) as observation:
            if observation is None:
                raise AssertionError("追踪已启用但未创建 span")
        return "追踪回调与 span 创建验证通过"

    def _check_tracing_redaction(self, context: _RunContext) -> str:
        _ = context
        raw = "token=conformance-secret-value api_key=conformance-secret-value"
        redacted = tracing_module.redact_trace_value(raw)
        if "conformance-secret-value" in str(redacted):
            raise AssertionError("追踪文本脱敏未屏蔽敏感值")
        mapped = tracing_module.redact_trace_value(
            {"api_key": "conformance-secret-value", "safe": "visible"}
        )
        if "conformance-secret-value" in str(mapped):
            raise AssertionError("追踪映射脱敏仍包含敏感值")
        if not isinstance(mapped, dict) or mapped.get("api_key") != "[REDACTED]":
            raise AssertionError("追踪脱敏未屏蔽敏感键")
        return "追踪载荷脱敏验证通过"


def run_agent_conformance(
    *,
    llm: BaseChatModel | None = None,
    settings: LLMSettings | None = None,
) -> AgentConformanceReport:
    """兼容入口：委托 `AgentConformanceRunner.run`。"""
    return AgentConformanceRunner(llm=llm, settings=settings).run()
