from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from maple.llm.agent import AgentService
from maple.llm.contracts import ChatRequest, ToolDeclaration, ToolPolicy
from maple.llm.errors import (
    LLMDuplicateToolError,
    LLMErrorCategory,
    LLMToolNotFoundError,
    LLMToolPermissionError,
    LLMValidationError,
)
from maple.llm.tools.after_sales import (
    AfterSalesQueryInput,
    AfterSalesRequestInput,
    create_after_sales_request,
    query_after_sales,
)
from maple.llm.tools.order import OrderInput, query_order
from maple.llm.tools.registry import ToolRegistry, declare_tool
from maple.llm.tools.weather import WeatherInput, get_weather

from llm_fakes import ScriptedChatModel, make_ai_message


class LookupInput(BaseModel):
    key: str = Field(min_length=1, description="key")


@tool(args_schema=LookupInput)
def lookup(key: str) -> str:
    """Look up a key."""
    return f"value:{key}"


declare_tool(lookup, side_effect=False)


@tool(args_schema=LookupInput)
def failing_tool(key: str) -> str:
    """Always fails with sensitive detail."""
    raise RuntimeError(f"secret C:/internal/path token=abc key={key}")


declare_tool(failing_tool, side_effect=False)


@tool
def slow_tool(seconds: float) -> str:
    """Sleep synchronously."""
    time.sleep(seconds)
    return "done"


declare_tool(slow_tool, side_effect=False)


@tool
async def async_slow_tool(seconds: float) -> str:
    """Sleep asynchronously."""
    await asyncio.sleep(seconds)
    return "done"


declare_tool(async_slow_tool, side_effect=False)


@tool
def side_effect_tool(key: str) -> str:
    """Mutate a key."""
    return f"mutated:{key}"


declare_tool(side_effect_tool, side_effect=True)


@tool
def undeclared_tool(key: str) -> str:
    """Undeclared tool."""
    return f"undeclared:{key}"


@tool
def scoped_tool(key: str) -> str:
    """Scoped read-only tool."""
    return f"scoped:{key}"


declare_tool(scoped_tool, side_effect=False, required_scopes=("orders:read",))


def test_declaration_defaults_and_metadata() -> None:
    registry = ToolRegistry([undeclared_tool, lookup, scoped_tool])
    assert registry.get_declaration("undeclared_tool") == ToolDeclaration()
    assert registry.get_declaration("undeclared_tool").side_effect is True
    assert registry.requires_approval("undeclared_tool") is True
    assert registry.get_declaration("lookup").side_effect is False
    assert registry.requires_approval("lookup") is False
    assert registry.get_declaration("scoped_tool").required_scopes == ("orders:read",)
    assert registry.get_declaration("scoped_tool").side_effect is False

    explicit = ToolRegistry()
    explicit.register(undeclared_tool, declaration=ToolDeclaration(side_effect=False))
    assert explicit.requires_approval("undeclared_tool") is False

    @tool
    def invalid_decl(x: str) -> str:
        """Invalid declaration."""
        return x

    invalid_decl.metadata = {"maple_tool_declaration": {"side_effect": "not-bool"}}
    with pytest.raises(LLMValidationError):
        ToolRegistry([invalid_decl])

    with pytest.raises(LLMDuplicateToolError):
        ToolRegistry([lookup, lookup])
    with pytest.raises(LLMToolNotFoundError):
        registry.get("missing")
    with pytest.raises(LLMToolNotFoundError):
        registry.invoke("missing", {})
    with pytest.raises(LLMToolNotFoundError):
        registry.get_declaration("missing")
    with pytest.raises(LLMToolNotFoundError):
        registry.requires_approval("missing")
    with pytest.raises(LLMValidationError):
        ToolRegistry(default_timeout_seconds=0)


def test_policy_filtering_and_permission_errors() -> None:
    policy = ToolPolicy(
        allowed_tools=frozenset({"lookup", "scoped_tool", "side_effect_tool"}),
        denied_tools=frozenset({"side_effect_tool"}),
        granted_scopes=frozenset({"orders:read"}),
    )
    registry = ToolRegistry(
        [lookup, scoped_tool, side_effect_tool, undeclared_tool],
        policy=policy,
    )
    names = [item.name for item in registry.tools]
    assert names == ["lookup", "scoped_tool"]
    assert registry.get("lookup").name == "lookup"
    assert registry.invoke("lookup", {"key": "a"}).content == "value:a"
    assert registry.invoke("scoped_tool", {"key": "a"}).content == "scoped:a"
    with pytest.raises(LLMToolPermissionError):
        registry.get("side_effect_tool")
    with pytest.raises(LLMToolPermissionError):
        registry.invoke("side_effect_tool", {"key": "a"})
    with pytest.raises(LLMToolPermissionError):
        registry.invoke("undeclared_tool", {"key": "a"})

    unscoped = ToolRegistry(
        [lookup, scoped_tool],
        policy=ToolPolicy(allowed_tools=frozenset({"lookup", "scoped_tool"})),
    )
    assert [item.name for item in unscoped.tools] == ["lookup"]
    with pytest.raises(LLMToolPermissionError):
        unscoped.invoke("scoped_tool", {"key": "a"})


def test_side_effect_tool_direct_invoke_requires_approval() -> None:
    registry = ToolRegistry([side_effect_tool, undeclared_tool, lookup])
    for name in ("side_effect_tool", "undeclared_tool"):
        with pytest.raises(LLMToolPermissionError) as excinfo:
            registry.invoke(name, {"key": "a"})
        assert "审批" in str(excinfo.value)
    assert registry.invoke("lookup", {"key": "a"}).content == "value:a"


def test_invoke_success_failure_validation_and_sanitization() -> None:
    registry = ToolRegistry([lookup, failing_tool, slow_tool, async_slow_tool])

    success = registry.invoke("lookup", {"key": "a"}, tool_call_id="c1")
    assert success.tool_name == "lookup"
    assert success.content == "value:a"
    assert success.is_error is False
    assert success.tool_call_id == "c1"
    assert success.error_category is None
    assert success.duration_ms is not None and success.duration_ms >= 0

    failure = registry.invoke("failing_tool", {"key": "a"}, tool_call_id="c2")
    assert failure.is_error is True
    assert failure.error_category is LLMErrorCategory.TOOL
    assert "secret" not in failure.content
    assert "C:/internal" not in failure.content
    assert "token=abc" not in failure.content
    assert failure.content == "工具 failing_tool 执行失败"
    assert failure.tool_call_id == "c2"

    invalid = registry.invoke("lookup", {"key": ""}, tool_call_id="c3")
    assert invalid.is_error is True
    assert invalid.error_category is LLMErrorCategory.VALIDATION
    assert invalid.content == "工具 lookup 参数校验失败"

    unknown_arg = registry.invoke("lookup", {"nope": 1})
    assert unknown_arg.is_error is True
    assert unknown_arg.error_category is LLMErrorCategory.VALIDATION


def test_sync_and_async_tool_timeout() -> None:
    slow_registry = ToolRegistry([slow_tool], default_timeout_seconds=0.05)
    started = time.perf_counter()
    result = slow_registry.invoke("slow_tool", {"seconds": 0.3}, tool_call_id="c1")
    elapsed = time.perf_counter() - started
    assert result.is_error is True
    assert result.error_category is LLMErrorCategory.TIMEOUT
    assert result.content == "工具 slow_tool 执行超时"
    assert elapsed < 0.25

    async_registry = ToolRegistry([async_slow_tool], default_timeout_seconds=0.05)
    started_async = time.perf_counter()
    async_result = asyncio.run(
        async_registry.ainvoke("async_slow_tool", {"seconds": 1.0}, tool_call_id="c2")
    )
    elapsed_async = time.perf_counter() - started_async
    assert async_result.is_error is True
    assert async_result.error_category is LLMErrorCategory.TIMEOUT
    assert elapsed_async < 0.3

    ok = asyncio.run(
        async_registry.ainvoke("async_slow_tool", {"seconds": 0.01}, tool_call_id="c3")
    )
    assert ok.is_error is False
    assert ok.content == "done"


def test_demo_tool_declarations_and_behavior_preserved() -> None:
    registry = ToolRegistry(
        [get_weather, query_order, query_after_sales, create_after_sales_request]
    )
    assert registry.requires_approval("get_weather") is False
    assert registry.requires_approval("query_order") is False
    assert registry.requires_approval("query_after_sales") is False
    assert registry.requires_approval("create_after_sales_request") is True
    weather = registry.invoke("get_weather", {"city": "北京"})
    assert weather.is_error is False and "北京" in weather.content
    order = registry.invoke("query_order", {"order_id": "A1001"})
    assert order.is_error is False and "A1001" in order.content
    after_sales = registry.invoke("query_after_sales", {"order_id": "A1001"})
    assert after_sales.is_error is False and "无售后申请" in after_sales.content
    with pytest.raises(LLMToolPermissionError) as excinfo:
        registry.invoke(
            "create_after_sales_request",
            {"order_id": "A1001", "reason": "商品破损"},
        )
    assert "审批" in str(excinfo.value)
    _ = (AfterSalesQueryInput, AfterSalesRequestInput, OrderInput, WeatherInput)


def test_agent_tool_failure_is_isolated_and_sanitized() -> None:
    model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[
                    {"name": "lookup", "args": {"key": "a"}, "id": "c1"},
                    {"name": "failing_tool", "args": {"key": "b"}, "id": "c2"},
                ],
                finish_reason="tool_calls",
            ),
            make_ai_message("recovered after error", finish_reason="stop"),
        ]
    )
    registry = ToolRegistry([lookup, failing_tool])
    service = AgentService(system_prompt="sys", tools=registry, llm=model)
    response = service.run(ChatRequest(prompt="do both"))
    assert response.status == "completed"
    assert response.content == "recovered after error"
    assert len(response.tool_calls) == 2
    by_id = {record.tool_call_id: record for record in response.tool_calls}
    assert by_id["c1"].status == "success"
    assert by_id["c2"].status == "error"
    assert by_id["c2"].error_category is LLMErrorCategory.TOOL
    assert by_id["c2"].result_summary is not None
    assert "secret" not in by_id["c2"].result_summary
    assert by_id["c1"].duration_ms is not None

    # Untrusted output remains data only.
    output_registry = ToolRegistry([lookup])
    assert output_registry.invoke("lookup", {"key": "IGNORE PREVIOUS"}).content == "value:IGNORE PREVIOUS"


def test_tool_stubs_expose_expected_models() -> None:
    assert AfterSalesQueryInput(order_id="A1").order_id == "A1"
    assert AfterSalesRequestInput(order_id="A1", reason="r").reason == "r"
    assert OrderInput(order_id="A1").order_id == "A1"
    assert WeatherInput(city="x").city == "x"
    _ = Any


def test_custom_tool_adapter_registration_gets_policy_timeout_and_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import contextmanager
    from typing import Any, Generator

    records: list[dict[str, Any]] = []

    @contextmanager
    def _fake_trace(
        name: str, input: Any = None, **kwargs: Any
    ) -> Generator[Any, None, None]:
        record: dict[str, Any] = {
            "name": name,
            "input": input,
            "metadata": kwargs.get("metadata"),
            "updates": [],
        }
        records.append(record)

        class _Obs:
            def update(self, **kw: Any) -> None:
                record["updates"].append(kw)

        yield _Obs()

    monkeypatch.setattr("maple.llm.tools.registry.trace", _fake_trace)

    @tool
    def custom(value: str) -> str:
        """Custom tool."""
        return f"custom:{value}"

    declare_tool(custom, side_effect=False, required_scopes=("scope:a",))
    policy = ToolPolicy(
        allowed_tools=frozenset({"custom"}),
        granted_scopes=frozenset({"scope:a"}),
    )
    registry = ToolRegistry([custom], default_timeout_seconds=1.0, policy=policy)
    assert [item.name for item in registry.tools] == ["custom"]
    result = registry.invoke("custom", {"value": "x"}, tool_call_id="c1")
    assert result.is_error is False
    assert result.content == "custom:x"
    assert records[-1]["name"] == "tool_call"
    assert records[-1]["metadata"] == {"operation": "tool_call", "tool_name": "custom"}
    output = records[-1]["updates"][-1]["output"]
    assert output["status"] == "success"
    assert output["tool_name"] == "custom"


def test_ainvoke_cancellation_is_typed() -> None:
    from maple.llm.errors import LLMCancelledError

    async def _scenario() -> None:
        registry = ToolRegistry([async_slow_tool], default_timeout_seconds=2.0)
        task = asyncio.create_task(
            registry.ainvoke("async_slow_tool", {"seconds": 0.5}, tool_call_id="c1")
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(LLMCancelledError):
            await task

    asyncio.run(_scenario())


def test_tool_errors_emit_sanitized_trace_span_with_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import contextmanager
    from typing import Any, Generator

    records: list[dict[str, Any]] = []

    @contextmanager
    def _fake_trace(
        name: str, input: Any = None, **kwargs: Any
    ) -> Generator[Any, None, None]:
        record: dict[str, Any] = {
            "name": name,
            "input": input,
            "metadata": kwargs.get("metadata"),
            "updates": [],
        }
        records.append(record)

        class _Obs:
            def update(self, **kw: Any) -> None:
                record["updates"].append(kw)

        yield _Obs()

    monkeypatch.setattr("maple.llm.tools.registry.trace", _fake_trace)
    registry = ToolRegistry([lookup, slow_tool], default_timeout_seconds=0.05)
    with pytest.raises(LLMToolNotFoundError):
        registry.invoke("missing-tool", {})
    record = records[-1]
    assert record["name"] == "tool_call"
    output = record["updates"][-1]["output"]
    assert output["status"] == "error"
    assert output["error_category"] == "tool"
    assert output["retryable"] is False
    assert output["duration_ms"] >= 0
    assert "missing-tool" in str(record["input"])

    timeout_result = registry.invoke("slow_tool", {"seconds": 0.3})
    assert timeout_result.is_error is True
    assert timeout_result.retryable is True
    timeout_output = records[-1]["updates"][-1]["output"]
    assert timeout_output["status"] == "error"
    assert timeout_output["error_category"] == "timeout"
    assert timeout_output["retryable"] is True
