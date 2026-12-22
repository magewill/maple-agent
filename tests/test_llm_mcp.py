from __future__ import annotations

import asyncio
import importlib.util
import json
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from typing import Any

import pytest
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from pydantic import SecretStr, ValidationError

from maple.llm.agent import AgentService
from maple.llm.contracts import (
    ApprovalDecision,
    ChatRequest,
    ToolDeclaration,
    ToolPolicy,
)
from maple.llm.errors import (
    LLMConfigurationError,
    LLMErrorCategory,
    LLMMcpConnectionError,
    LLMMcpError,
    LLMMissingDependencyError,
    LLMTimeoutError,
    LLMToolPermissionError,
)
from maple.llm.mcp.config import ENV_MCP_SERVERS, load_mcp_settings
from maple.llm.mcp.contracts import (
    MCP_TOOL_NAME_MAX_LENGTH,
    McpServerConfig,
    McpSettings,
    McpTransport,
    normalize_mcp_tool_name,
)
from maple.llm.mcp.provider import (
    MCP_METADATA_KEY,
    McpAdapter,
    McpAdapterFactory,
    McpToolProvider,
    build_fastmcp_transport,
    build_mcp_adapter,
)
from maple.llm.session import InMemorySessionStore
from maple.llm.tools.registry import ToolRegistry

from maple.llm.testing import ScriptedChatModel, make_ai_message


def _detect_fastmcp() -> tuple[bool, str]:
    for module_name in ("fastmcp", "mcp"):
        try:
            spec = importlib.util.find_spec(module_name)
        except Exception as exc:  # noqa: BLE001 可选依赖异常按跳过处理
            return False, f"MCP 可选依赖 {module_name} 不可用: {type(exc).__name__}"
        if spec is None:
            return (
                False,
                f"MCP 可选依赖 {module_name} 未安装（请执行 uv sync --extra mcp）",
            )
    try:
        from fastmcp import FastMCP  # type: ignore[import-not-found]
        from langchain.mcp import MCPAdapter  # type: ignore[import-not-found]

        _ = (FastMCP, MCPAdapter)
    except Exception as exc:  # noqa: BLE001 可选依赖导入失败按跳过处理
        return False, f"MCP 可选依赖导入失败: {type(exc).__name__}"
    return True, ""


FASTMCP_AVAILABLE, _FASTMCP_SKIP_REASON = _detect_fastmcp()


def _set_item(mapping: Any, key: str, value: Any) -> None:
    mapping[key] = value


def _http_server(server_id: str = "remote", **overrides: Any) -> McpServerConfig:
    data: dict[str, Any] = {
        "server_id": server_id,
        "transport": "http",
        "url": "https://mcp.example.invalid/mcp",
    }
    data.update(overrides)
    return McpServerConfig.model_validate(data)


def _stdio_server(server_id: str = "local", **overrides: Any) -> McpServerConfig:
    data: dict[str, Any] = {
        "server_id": server_id,
        "transport": "stdio",
        "command": "python",
        "args": ["server.py"],
    }
    data.update(overrides)
    return McpServerConfig.model_validate(data)


def _make_mcp_tool(
    name: str,
    *,
    result: Any = None,
    error: BaseException | None = None,
    annotations: dict[str, Any] | None = None,
    description: str | None = None,
    args_schema: Any = None,
    calls: list[dict[str, Any]] | None = None,
    delay: float = 0.0,
) -> StructuredTool:
    schema = args_schema or {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }

    async def _coroutine(**kwargs: Any) -> Any:
        if calls is not None:
            calls.append(dict(kwargs))
        if delay:
            await asyncio.sleep(delay)
        if error is not None:
            raise error
        if callable(result):
            return result(**kwargs)
        if result is not None:
            return result
        return (
            [{"type": "text", "text": f"{name}:{kwargs.get('query', '')}"}],
            None,
        )

    metadata: dict[str, Any] | None = None
    if annotations is not None:
        metadata = {"mcp": {"tool": {"annotations": annotations}}}
    return StructuredTool(
        name=name,
        description=f"Tool {name}" if description is None else description,
        args_schema=schema,
        coroutine=_coroutine,
        metadata=metadata,
        response_format="content_and_artifact",
    )


class FakeAdapter:
    def __init__(self, tools: Sequence[BaseTool], *, delay: float = 0.0) -> None:
        self._tools = list(tools)
        self._delay = delay
        self.list_calls = 0

    async def list_tools(self) -> list[BaseTool]:
        self.list_calls += 1
        if self._delay:
            await asyncio.sleep(self._delay)
        return list(self._tools)


class FailingAdapter:
    def __init__(self, error: BaseException) -> None:
        self._error = error

    async def list_tools(self) -> list[BaseTool]:
        raise self._error


class RawToolsAdapter:
    def __init__(self, value: Any) -> None:
        self._value = value

    async def list_tools(self) -> Any:
        return self._value


def _single_adapter_factory(adapter: Any) -> Callable[[McpServerConfig], Any]:
    def _factory(config: McpServerConfig) -> Any:
        _ = config
        return adapter

    return _factory


def test_mcp_public_exports_are_curated() -> None:
    import maple.llm.mcp as mcp_package

    expected = {
        "ENV_MCP_SERVERS",
        "McpAdapter",
        "McpServerConfig",
        "McpSettings",
        "McpToolProvider",
        "build_mcp_adapter",
        "load_mcp_settings",
    }
    assert set(mcp_package.__all__) == expected
    for name in expected:
        assert hasattr(mcp_package, name), name
    assert not hasattr(mcp_package, "McpAdapterFactory")


def test_load_mcp_settings_from_mapping_and_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []

    def _fake_load_env() -> None:
        calls.append(True)

    monkeypatch.setattr("maple.llm.mcp.config.load_env", _fake_load_env)
    monkeypatch.setenv(
        ENV_MCP_SERVERS,
        json.dumps(
            {
                " local ": {
                    "transport": "stdio",
                    "command": " python ",
                    "args": ["-m", "server"],
                    "env": {"API_TOKEN": "stdio-secret"},
                    "cwd": " /tmp/work ",
                    "allowed_tools": [" search ", "mutate"],
                    "denied_tools": ["danger"],
                    "tool_declarations": {
                        "search": {"side_effect": False, "required_scopes": ["docs:read"]}
                    },
                    "trust_read_only_hints": True,
                },
                "remote": {
                    "transport": "http",
                    "url": " https://mcp.example.invalid/mcp ",
                    "headers": {"Authorization": "Bearer http-secret"},
                    "timeout_seconds": 12.5,
                },
            }
        ),
    )
    settings = load_mcp_settings()
    assert calls == [True]
    assert [server.server_id for server in settings.servers] == ["local", "remote"]
    local, remote = settings.servers
    assert local.transport is McpTransport.STDIO
    assert local.command == "python"
    assert local.args == ("-m", "server")
    assert local.env["API_TOKEN"].get_secret_value() == "stdio-secret"
    assert local.cwd == "/tmp/work"
    assert local.allowed_tools == frozenset({"search", "mutate"})
    assert local.denied_tools == frozenset({"danger"})
    assert local.tool_declarations["search"].side_effect is False
    assert local.tool_declarations["search"].required_scopes == ("docs:read",)
    assert local.trust_read_only_hints is True
    assert remote.transport is McpTransport.HTTP
    assert remote.url == "https://mcp.example.invalid/mcp"
    assert remote.headers["Authorization"].get_secret_value() == "Bearer http-secret"
    assert remote.timeout_seconds == 12.5
    assert "stdio-secret" not in repr(settings)
    assert "http-secret" not in repr(settings)

    monkeypatch.setenv(
        ENV_MCP_SERVERS,
        json.dumps(
            [
                {
                    "server_id": "sse-server",
                    "transport": "sse",
                    "url": "https://mcp.example.invalid/sse",
                }
            ]
        ),
    )
    list_settings = load_mcp_settings()
    assert len(list_settings.servers) == 1
    assert list_settings.servers[0].server_id == "sse-server"
    assert list_settings.servers[0].transport is McpTransport.SSE

    monkeypatch.setenv(ENV_MCP_SERVERS, "[]")
    assert load_mcp_settings().servers == ()


def test_load_mcp_settings_errors_are_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "Bearer top-secret-value"
    with pytest.raises(LLMConfigurationError) as excinfo:
        load_mcp_settings()
    assert ENV_MCP_SERVERS in str(excinfo.value)

    monkeypatch.setenv(ENV_MCP_SERVERS, "   ")
    with pytest.raises(LLMConfigurationError) as excinfo:
        load_mcp_settings()
    assert ENV_MCP_SERVERS in str(excinfo.value)

    monkeypatch.setenv(
        ENV_MCP_SERVERS,
        f'{{"remote": {{"transport": "http", "url": "https://x.invalid", '
        f'"headers": {{"Authorization": "{secret}"}}}}',
    )
    with pytest.raises(LLMConfigurationError) as excinfo:
        load_mcp_settings()
    assert "JSON" in str(excinfo.value)
    assert "top-secret-value" not in str(excinfo.value)

    monkeypatch.setenv(ENV_MCP_SERVERS, json.dumps({"remote": "not-an-object"}))
    with pytest.raises(LLMConfigurationError) as excinfo:
        load_mcp_settings()
    assert "remote" in str(excinfo.value)

    monkeypatch.setenv(ENV_MCP_SERVERS, json.dumps([1, 2]))
    with pytest.raises(LLMConfigurationError):
        load_mcp_settings()

    monkeypatch.setenv(
        ENV_MCP_SERVERS,
        json.dumps({"remote": {"server_id": "other", "transport": "http", "url": "https://x.invalid"}}),
    )
    with pytest.raises(LLMConfigurationError) as excinfo:
        load_mcp_settings()
    assert "server_id" in str(excinfo.value)

    monkeypatch.setenv(
        ENV_MCP_SERVERS,
        json.dumps(
            {
                "remote": {
                    "transport": "grpc",
                    "url": "https://x.invalid",
                    "headers": {"Authorization": secret},
                }
            }
        ),
    )
    with pytest.raises(LLMConfigurationError) as excinfo:
        load_mcp_settings()
    error = excinfo.value
    assert "top-secret-value" not in str(error)
    assert error.__cause__ is None or "top-secret-value" not in repr(error.__cause__)

    monkeypatch.setenv(
        ENV_MCP_SERVERS,
        json.dumps(
            [
                {"server_id": "dup", "transport": "http", "url": "https://x.invalid"},
                {"server_id": "dup", "transport": "http", "url": "https://y.invalid"},
            ]
        ),
    )
    with pytest.raises(LLMConfigurationError) as excinfo:
        load_mcp_settings()
    assert "dup" in str(excinfo.value)


def test_mcp_server_config_validation_and_secret_hygiene() -> None:
    stdio = _stdio_server(
        args=["--flag"],
        env={"KEY": SecretStr("secret-value")},
        cwd="/tmp",
    )
    assert stdio.transport is McpTransport.STDIO
    assert stdio.timeout_seconds == 30.0
    assert stdio.enabled is True
    assert stdio.allowed_tools is None
    assert stdio.trust_read_only_hints is False

    http = _http_server(headers={"Authorization": SecretStr("Bearer secret")})
    assert http.headers["Authorization"].get_secret_value() == "Bearer secret"
    assert "secret" not in repr(http)
    assert "secret" not in http.model_dump_json()

    declared = _http_server(
        headers={"Authorization": SecretStr("Bearer secret")},
        tool_declarations={"search": {"side_effect": False, "required_scopes": ["docs:read"]}},
    )
    dumped = json.loads(declared.model_dump_json())
    assert dumped["tool_declarations"]["search"]["side_effect"] is False
    assert dumped["headers"]["Authorization"] == "**********"

    sse = _http_server(transport="sse", url="https://mcp.example.invalid/sse")
    assert sse.transport is McpTransport.SSE
    port_url = _http_server("port", url="https://mcp.example.invalid:8443/mcp")
    assert port_url.url == "https://mcp.example.invalid:8443/mcp"

    with pytest.raises(ValidationError):
        stdio.enabled = False  # type: ignore[misc]

    # 冻结模型内部映射必须不可变，且默认空映射已冻结。
    for mapping, key, value in (
        (stdio.env, "X", SecretStr("v")),
        (http.headers, "X", SecretStr("v")),
        (declared.tool_declarations, "X", ToolDeclaration()),
        (_http_server("fresh").env, "X", SecretStr("v")),
        (_http_server("fresh").headers, "X", SecretStr("v")),
        (_http_server("fresh").tool_declarations, "X", ToolDeclaration()),
    ):
        with pytest.raises(TypeError):
            _set_item(mapping, key, value)

    invalid_cases: list[dict[str, Any]] = [
        {"server_id": "bad id", "transport": "http", "url": "https://x.invalid"},
        {"server_id": "-bad", "transport": "http", "url": "https://x.invalid"},
        {"server_id": " ", "transport": "http", "url": "https://x.invalid"},
        {"server_id": "s", "transport": "stdio"},
        {"server_id": "s", "transport": "stdio", "command": "python", "url": "https://x.invalid"},
        {
            "server_id": "s",
            "transport": "stdio",
            "command": "python",
            "headers": {"Authorization": "Bearer x"},
        },
        {"server_id": "s", "transport": "http"},
        {"server_id": "s", "transport": "http", "url": "ftp://x.invalid"},
        {"server_id": "s", "transport": "http", "url": "https://user:pass@x.invalid"},
        {"server_id": "s", "transport": "http", "url": "https://x.invalid/a b"},
        {"server_id": "s", "transport": "http", "url": "https://:443"},
        {"server_id": "s", "transport": "http", "url": "https://:foo"},
        {"server_id": "s", "transport": "http", "url": "https://."},
        {"server_id": "s", "transport": "http", "url": "https://x.invalid:99999"},
        {"server_id": "s", "transport": "http", "url": "https://x.invalid:0"},
        {
            "server_id": "s",
            "transport": "http",
            "url": "https://x.invalid",
            "command": "python",
        },
        {
            "server_id": "s",
            "transport": "http",
            "url": "https://x.invalid",
            "args": ["--flag"],
        },
        {
            "server_id": "s",
            "transport": "http",
            "url": "https://x.invalid",
            "env": {"KEY": "value"},
        },
        {"server_id": "s", "transport": "sse", "url": "https://x.invalid", "cwd": "/tmp"},
        {"server_id": "s", "transport": "stdio", "command": " "},
        {"server_id": "s", "transport": "stdio", "command": "python", "args": [" "]},
        {
            "server_id": "s",
            "transport": "stdio",
            "command": "python",
            "env": {"": "value"},
        },
        {
            "server_id": "s",
            "transport": "stdio",
            "command": "python",
            "env": {"KEY": "  "},
        },
        {
            "server_id": "s",
            "transport": "http",
            "url": "https://x.invalid",
            "allowed_tools": [" "],
        },
        {
            "server_id": "s",
            "transport": "http",
            "url": "https://x.invalid",
            "tool_declarations": {" ": {"side_effect": False}},
        },
        {
            "server_id": "s",
            "transport": "http",
            "url": "https://x.invalid",
            "timeout_seconds": 0,
        },
        {
            "server_id": "s",
            "transport": "http",
            "url": "https://x.invalid",
            "timeout_seconds": True,
        },
        {
            "server_id": "s",
            "transport": "http",
            "url": "https://x.invalid",
            "trust_readonly_hints": True,
        },
        {
            "server_id": "s",
            "transport": "http",
            "url": "https://x.invalid",
            "denied_tool": ["a"],
        },
        {
            "server_id": "s",
            "transport": "http",
            "url": "https://x.invalid",
            "headers": {" A ": "x", "A": "y"},
        },
        {
            "server_id": "s",
            "transport": "http",
            "url": "https://x.invalid",
            "tool_declarations": {
                " a ": {"side_effect": False},
                "a": {"side_effect": True},
            },
        },
    ]
    for case in invalid_cases:
        with pytest.raises(ValidationError):
            McpServerConfig.model_validate(case)

    with pytest.raises(ValidationError) as excinfo:
        McpServerConfig.model_validate(
            {
                "server_id": "s",
                "transport": "bad",
                "url": "https://x.invalid",
                "headers": {"Authorization": "Bearer hidden-secret"},
            }
        )
    assert "hidden-secret" not in str(excinfo.value)

    with pytest.raises(ValidationError):
        McpSettings(
            servers=(
                _http_server("dup"),
                _http_server("dup"),
            )
        )
    with pytest.raises(ValidationError):
        McpSettings.model_validate({"servers": [], "unknown": True})
    paired = McpSettings(servers=(_http_server("a"), _http_server("b")))
    assert [server.server_id for server in paired.servers] == ["a", "b"]


def test_normalize_mcp_tool_name() -> None:
    assert normalize_mcp_tool_name("weather", "get.forecast/v2") == "weather__get_forecast_v2"
    assert normalize_mcp_tool_name("a-b", "x y") == "a-b__x_y"
    long_name = normalize_mcp_tool_name("server", "x" * 100)
    assert len(long_name) <= MCP_TOOL_NAME_MAX_LENGTH
    assert long_name == normalize_mcp_tool_name("server", "x" * 100)
    assert long_name != normalize_mcp_tool_name("server", "x" * 99 + "y")
    assert long_name[-9] == "_"
    assert len(long_name.rsplit("_", 1)[-1]) == 8
    short = normalize_mcp_tool_name("server", "x" * 40)
    assert len(short) <= MCP_TOOL_NAME_MAX_LENGTH


def test_provider_discovers_adapts_filters_and_metadata() -> None:
    scope_calls: list[McpServerConfig] = []
    search = _make_mcp_tool(
        "search",
        annotations={"read_only_hint": True},
        description="",
    )
    mutate = _make_mcp_tool("mutate")
    denied = _make_mcp_tool("denied")
    excluded = _make_mcp_tool("excluded")
    adapter = FakeAdapter([search, mutate, denied, excluded])

    def _factory(config: McpServerConfig) -> FakeAdapter:
        scope_calls.append(config)
        return adapter

    config = _http_server(
        "remote",
        allowed_tools=[" search ", "mutate", "denied"],
        denied_tools=["denied"],
        tool_declarations={
            "search": {"side_effect": False, "required_scopes": ["docs:read"]}
        },
    )
    disabled = _stdio_server("disabled", enabled=False)
    provider = McpToolProvider([config, disabled], adapter_factory=_factory)
    assert provider.servers == (config, disabled)

    async def _load() -> list[BaseTool]:
        async with provider as entered:
            assert entered is provider
            tools = await entered.get_tools()
        await provider.aclose()
        return tools

    tools = asyncio.run(_load())
    assert scope_calls == [config]
    assert adapter.list_calls == 1
    assert [tool.name for tool in tools] == ["remote__search", "remote__mutate"]
    search_tool, mutate_tool = tools

    assert search_tool.description == "MCP tool search"
    assert isinstance(search_tool.args_schema, dict)
    assert search_tool.metadata is not None
    assert search_tool.metadata[MCP_METADATA_KEY] == {
        "server_id": "remote",
        "original_name": "search",
        "transport": "http",
    }
    assert search_tool.metadata["mcp"] == {"tool": {"annotations": {"read_only_hint": True}}}
    assert search_tool.metadata["maple_tool_declaration"] == {
        "side_effect": False,
        "required_scopes": ["docs:read"],
    }

    assert mutate_tool.metadata is not None
    assert mutate_tool.metadata[MCP_METADATA_KEY] == {
        "server_id": "remote",
        "original_name": "mutate",
        "transport": "http",
    }
    assert mutate_tool.metadata["maple_tool_declaration"] == {
        "side_effect": True,
        "required_scopes": [],
    }

    registry = ToolRegistry(
        tools,
        policy=ToolPolicy(granted_scopes=frozenset({"docs:read"})),
    )
    assert registry.requires_approval("remote__search") is False
    assert registry.requires_approval("remote__mutate") is True
    assert registry.invoke("remote__search", {"query": "abc"}, tool_call_id="c1").content == "search:abc"
    with pytest.raises(LLMToolPermissionError):
        registry.invoke("remote__mutate", {"query": "abc"})

    scoped_registry = ToolRegistry(
        tools,
        policy=ToolPolicy(
            allowed_tools=frozenset({"remote__search"}),
            granted_scopes=frozenset(),
        ),
    )
    assert [tool.name for tool in scoped_registry.tools] == []
    with pytest.raises(LLMToolPermissionError):
        scoped_registry.invoke("remote__search", {"query": "abc"})


def test_provider_read_only_hints_are_untrusted_by_default() -> None:
    hinted = _make_mcp_tool("hinted", annotations={"read_only_hint": True})
    camel_hint = _make_mcp_tool("camel", annotations={"readOnlyHint": True})
    explicit_true = _make_mcp_tool("explicit_true", annotations={"read_only_hint": True})

    default_provider = McpToolProvider(
        [_http_server("default")],
        adapter_factory=_single_adapter_factory(FakeAdapter([hinted, camel_hint])),
    )
    default_tools = asyncio.run(default_provider.get_tools())
    default_registry = ToolRegistry(default_tools)
    assert default_registry.requires_approval("default__hinted") is True
    assert default_registry.requires_approval("default__camel") is True

    trusted_config = _http_server(
        "trusted",
        trust_read_only_hints=True,
        tool_declarations={"explicit_true": {"side_effect": True}},
    )
    trusted_provider = McpToolProvider(
        [trusted_config],
        adapter_factory=_single_adapter_factory(
            FakeAdapter([hinted, camel_hint, explicit_true])
        ),
    )
    trusted_tools = asyncio.run(trusted_provider.get_tools())
    trusted_registry = ToolRegistry(trusted_tools)
    assert trusted_registry.requires_approval("trusted__hinted") is False
    assert trusted_registry.requires_approval("trusted__camel") is False
    assert trusted_registry.requires_approval("trusted__explicit_true") is True
    assert trusted_registry.invoke("trusted__hinted", {"query": "hi"}).content == "hinted:hi"

    explicit_false = _make_mcp_tool("plain")
    override_provider = McpToolProvider(
        [
            _http_server(
                "override",
                tool_declarations={"plain": {"side_effect": False, "required_scopes": []}},
            )
        ],
        adapter_factory=_single_adapter_factory(FakeAdapter([explicit_false])),
    )
    override_tools = asyncio.run(override_provider.get_tools())
    assert ToolRegistry(override_tools).requires_approval("override__plain") is False


def test_provider_normalizes_mcp_results_and_supports_sync_async_calls() -> None:
    calls: list[dict[str, Any]] = []
    text_tool = _make_mcp_tool(
        "text",
        result=(
            [
                {"type": "text", "text": "line1", "id": "lc_1"},
                {"type": "image", "base64": "abc", "mime_type": "image/png"},
                {"type": "file", "url": "https://x.invalid/f", "mime_type": "application/pdf"},
            ],
            {"structured_content": {"ignored": True}},
        ),
        calls=calls,
    )
    structured_tool = _make_mcp_tool(
        "structured",
        result=([], {"structured_content": {"b": 2, "a": [1, "中文"]}}),
    )
    empty_tool = _make_mcp_tool("empty", result=([], None))
    string_tool = _make_mcp_tool("string", result="plain string")
    audio_tool = _make_mcp_tool("audio", result=([{"type": "audio"}], None))

    names = ["text", "structured", "empty", "string", "audio"]
    config = _http_server(
        "norm",
        tool_declarations={
            name: {"side_effect": False, "required_scopes": []} for name in names
        },
    )
    provider = McpToolProvider(
        [config],
        adapter_factory=_single_adapter_factory(
            FakeAdapter([text_tool, structured_tool, empty_tool, string_tool, audio_tool])
        ),
    )
    tools = asyncio.run(provider.get_tools())
    registry = ToolRegistry(tools, default_timeout_seconds=2.0)

    result = registry.invoke("norm__text", {"query": "q1"})
    assert result.is_error is False
    assert result.content == "line1\n[image content]\n[file content]"
    assert calls == [{"query": "q1"}]

    async_result = asyncio.run(
        registry.ainvoke("norm__text", {"query": "q2"}, tool_call_id="c2")
    )
    assert async_result.is_error is False
    assert async_result.content == "line1\n[image content]\n[file content]"
    assert calls == [{"query": "q1"}, {"query": "q2"}]

    assert registry.invoke("norm__structured", {"query": "q"}).content == json.dumps(
        {"a": [1, "中文"], "b": 2}, ensure_ascii=False, sort_keys=True
    )
    assert registry.invoke("norm__empty", {"query": "q"}).content == ""
    assert registry.invoke("norm__string", {"query": "q"}).content == "plain string"
    assert registry.invoke("norm__audio", {"query": "q"}).content == "[audio content]"

    # 同步调用可在已有事件循环内通过桥接线程执行。
    adapted = {tool.name: tool for tool in tools}["norm__text"]

    async def _invoke_inside_loop() -> str:
        return adapted.invoke({"query": "q3"})

    assert asyncio.run(_invoke_inside_loop()) == "line1\n[image content]\n[file content]"
    assert calls[-1] == {"query": "q3"}


def test_provider_maps_discovery_errors_and_timeouts() -> None:
    provider = McpToolProvider(
        [_http_server("missing", enabled=True)],
        adapter_factory=_single_adapter_factory(
            FailingAdapter(ImportError("No module named 'fastmcp'"))
        ),
    )
    with pytest.raises(LLMMissingDependencyError) as excinfo:
        asyncio.run(provider.get_tools())
    error = excinfo.value
    assert error.category is LLMErrorCategory.MISSING_DEPENDENCY
    assert error.retryable is False
    assert error.context["server_id"] == "missing"
    assert "fastmcp" in str(error)
    assert "uv sync --extra mcp" in str(error)

    named_provider = McpToolProvider(
        [_http_server("named")],
        adapter_factory=_single_adapter_factory(
            FailingAdapter(ModuleNotFoundError("No module named 'fastmcp'", name="fastmcp"))
        ),
    )
    with pytest.raises(LLMMissingDependencyError) as named_exc:
        asyncio.run(named_provider.get_tools())
    assert named_exc.value.context["dependency"] == "fastmcp"

    connection_provider = McpToolProvider(
        [_http_server("conn")],
        adapter_factory=_single_adapter_factory(
            FailingAdapter(ConnectionError("http://user:pass@internal.invalid failed"))
        ),
    )
    with pytest.raises(LLMMcpConnectionError) as conn_exc:
        asyncio.run(connection_provider.get_tools())
    assert conn_exc.value.category is LLMErrorCategory.MCP
    assert conn_exc.value.retryable is True
    assert "user:pass" not in str(conn_exc.value)
    assert "internal.invalid" not in str(conn_exc.value)
    assert conn_exc.value.context["server_id"] == "conn"

    class _WrappedAdapter:
        async def list_tools(self) -> list[BaseTool]:
            try:
                raise ConnectionError("secret-connection-detail")
            except ConnectionError as exc:
                raise RuntimeError("outer-secret") from exc

    wrapped_provider = McpToolProvider(
        [_http_server("wrapped")], adapter_factory=_single_adapter_factory(_WrappedAdapter())
    )
    with pytest.raises(LLMMcpConnectionError) as wrapped_exc:
        asyncio.run(wrapped_provider.get_tools())
    assert "secret-connection-detail" not in str(wrapped_exc.value)
    assert "outer-secret" not in str(wrapped_exc.value)

    generic_provider = McpToolProvider(
        [_http_server("generic")],
        adapter_factory=_single_adapter_factory(
            FailingAdapter(ValueError("token=abc secret-detail"))
        ),
    )
    with pytest.raises(LLMMcpError) as generic_exc:
        asyncio.run(generic_provider.get_tools())
    assert generic_exc.value.category is LLMErrorCategory.MCP
    assert generic_exc.value.retryable is False
    assert "secret-detail" not in str(generic_exc.value)
    assert "token=abc" not in str(generic_exc.value)
    assert generic_exc.value.context["server_id"] == "generic"

    timeout_provider = McpToolProvider(
        [_http_server("slow", timeout_seconds=0.02)],
        adapter_factory=_single_adapter_factory(FakeAdapter([], delay=0.2)),
    )
    with pytest.raises(LLMTimeoutError) as timeout_exc:
        asyncio.run(timeout_provider.get_tools())
    assert timeout_exc.value.category is LLMErrorCategory.TIMEOUT
    assert timeout_exc.value.retryable is True
    assert timeout_exc.value.context["server_id"] == "slow"

    def _slow_factory(config: McpServerConfig) -> FakeAdapter:
        _ = config
        time.sleep(0.2)
        return FakeAdapter([])

    factory_timeout_provider = McpToolProvider(
        [_http_server("slow-factory", timeout_seconds=0.02)],
        adapter_factory=_slow_factory,
    )
    started = time.perf_counter()
    with pytest.raises(LLMTimeoutError) as factory_exc:
        asyncio.run(factory_timeout_provider.get_tools())
    elapsed = time.perf_counter() - started
    assert factory_exc.value.category is LLMErrorCategory.TIMEOUT
    assert factory_exc.value.retryable is True
    assert factory_exc.value.context["server_id"] == "slow-factory"
    assert elapsed < 0.15

    for raw_tools in ("not-a-tool-list", [object()], None, 123):
        invalid_provider = McpToolProvider(
            [_http_server("invalid")],
            adapter_factory=_single_adapter_factory(RawToolsAdapter(raw_tools)),
        )
        with pytest.raises(LLMMcpError):
            asyncio.run(invalid_provider.get_tools())


def test_provider_detects_name_conflicts_and_invalid_configs() -> None:
    conflict_tools = [_make_mcp_tool("a.b"), _make_mcp_tool("a/b")]
    provider = McpToolProvider(
        [_http_server("dup")],
        adapter_factory=_single_adapter_factory(FakeAdapter(conflict_tools)),
    )
    with pytest.raises(LLMMcpError) as excinfo:
        asyncio.run(provider.get_tools())
    assert "冲突" in str(excinfo.value)
    assert excinfo.value.context["server_id"] == "dup"

    first = _make_mcp_tool("b__c")
    second = _make_mcp_tool("c")
    adapters: dict[str, FakeAdapter] = {
        "a": FakeAdapter([first]),
        "a__b": FakeAdapter([second]),
    }
    cross_provider = McpToolProvider(
        [_http_server("a"), _http_server("a__b")],
        adapter_factory=lambda config: adapters[config.server_id],
    )
    with pytest.raises(LLMMcpError) as cross_exc:
        asyncio.run(cross_provider.get_tools())
    assert "a__b__c" in str(cross_exc.value)
    assert cross_exc.value.context["server_id"] == "a__b"

    with pytest.raises(LLMConfigurationError):
        McpToolProvider([_http_server("dup"), _http_server("dup")])
    with pytest.raises(LLMConfigurationError):
        McpToolProvider(["not-a-config"])  # type: ignore[list-item]
    with pytest.raises(LLMConfigurationError):
        McpToolProvider(None)  # type: ignore[arg-type]


def test_provider_tool_call_error_mapping_and_timeout() -> None:
    connection_tool = _make_mcp_tool(
        "conn", error=ConnectionError("http://user:pass@x.invalid secret")
    )
    timeout_tool = _make_mcp_tool("slow", error=TimeoutError("secret-timeout"), delay=0.05)
    config = _http_server(
        "remote",
        timeout_seconds=0.02,
        tool_declarations={
            "conn": {"side_effect": False, "required_scopes": []},
            "slow": {"side_effect": False, "required_scopes": []},
        },
    )
    provider = McpToolProvider(
        [config],
        adapter_factory=_single_adapter_factory(FakeAdapter([connection_tool, timeout_tool])),
    )
    tools = asyncio.run(provider.get_tools())
    registry = ToolRegistry(tools, default_timeout_seconds=2.0)

    conn_result = registry.invoke("remote__conn", {"query": "x"})
    assert conn_result.is_error is True
    assert conn_result.error_category is LLMErrorCategory.MCP
    assert conn_result.retryable is True
    assert "user:pass" not in conn_result.content
    assert "secret" not in conn_result.content

    sync_timeout_result = registry.invoke("remote__slow", {"query": "x"})
    assert sync_timeout_result.is_error is True
    assert sync_timeout_result.error_category is LLMErrorCategory.TIMEOUT
    assert sync_timeout_result.retryable is True
    assert "secret-timeout" not in sync_timeout_result.content

    timeout_result = asyncio.run(registry.ainvoke("remote__slow", {"query": "x"}))
    assert timeout_result.is_error is True
    assert timeout_result.error_category is LLMErrorCategory.TIMEOUT
    assert timeout_result.retryable is True
    assert "secret-timeout" not in timeout_result.content

    async_conn_result = asyncio.run(registry.ainvoke("remote__conn", {"query": "x"}))
    assert async_conn_result.is_error is True
    assert async_conn_result.error_category is LLMErrorCategory.MCP
    assert async_conn_result.retryable is True

    slow_adapted = {tool.name: tool for tool in tools}["remote__slow"]

    async def _bridge_timeout() -> None:
        with pytest.raises(LLMTimeoutError):
            slow_adapted.invoke({"query": "x"})

    asyncio.run(_bridge_timeout())


def _wrapped_tool_exception(cause: BaseException) -> ToolException:
    error = ToolException("wrapped MCP failure")
    error.__cause__ = cause
    return error


def test_provider_maps_wrapped_tool_exceptions_and_retryable() -> None:
    from maple.llm.tools.registry import _tool_message_from_result

    raw_tools = [
        _make_mcp_tool("conn", error=_wrapped_tool_exception(ConnectionError("http://user:pass@internal secret"))),
        _make_mcp_tool("dep", error=_wrapped_tool_exception(ImportError("No module named 'fastmcp'"))),
        _make_mcp_tool("timeout", error=_wrapped_tool_exception(TimeoutError("secret-timeout-detail"))),
        _make_mcp_tool("generic", error=_wrapped_tool_exception(ValueError("token=abc secret-value"))),
        _make_mcp_tool("server", error=ToolException("server failure secret")),
        _make_mcp_tool("direct", error=LLMMcpConnectionError("secret-connection")),
    ]
    names = ["conn", "dep", "timeout", "generic", "server", "direct"]
    config = _http_server(
        "remote",
        tool_declarations={
            name: {"side_effect": False, "required_scopes": []} for name in names
        },
    )
    provider = McpToolProvider(
        [config],
        adapter_factory=_single_adapter_factory(FakeAdapter(raw_tools)),
    )
    tools = asyncio.run(provider.get_tools())
    registry = ToolRegistry(tools, default_timeout_seconds=2.0)

    conn = registry.invoke("remote__conn", {"query": "x"}, tool_call_id="c1")
    assert conn.is_error is True
    assert conn.error_category is LLMErrorCategory.MCP
    assert conn.retryable is True
    assert "user:pass" not in conn.content
    assert "secret" not in conn.content
    assert _tool_message_from_result(conn, "c1").artifact["retryable"] is True

    async_conn = asyncio.run(
        registry.ainvoke("remote__conn", {"query": "x"}, tool_call_id="c2")
    )
    assert async_conn.error_category is LLMErrorCategory.MCP
    assert async_conn.retryable is True

    timeout_result = asyncio.run(
        registry.ainvoke("remote__timeout", {"query": "x"}, tool_call_id="c3")
    )
    assert timeout_result.error_category is LLMErrorCategory.TIMEOUT
    assert timeout_result.retryable is True
    assert "secret-timeout-detail" not in timeout_result.content

    dep_result = registry.invoke("remote__dep", {"query": "x"})
    assert dep_result.is_error is True
    assert dep_result.error_category is LLMErrorCategory.MISSING_DEPENDENCY
    assert dep_result.retryable is False

    generic_result = registry.invoke("remote__generic", {"query": "x"})
    assert generic_result.is_error is True
    assert generic_result.error_category is LLMErrorCategory.MCP
    assert generic_result.retryable is False
    assert "token=abc" not in generic_result.content
    assert "secret-value" not in generic_result.content

    server_result = registry.invoke("remote__server", {"query": "x"})
    assert server_result.is_error is True
    assert server_result.error_category is LLMErrorCategory.TOOL
    assert server_result.retryable is False
    assert "server failure secret" not in server_result.content

    direct_result = registry.invoke("remote__direct", {"query": "x"}, tool_call_id="c6")
    assert direct_result.is_error is True
    assert direct_result.error_category is LLMErrorCategory.MCP
    assert direct_result.retryable is True
    assert _tool_message_from_result(direct_result, "c6").artifact["retryable"] is True
    assert "secret-connection" not in direct_result.content


def test_provider_sync_only_tools_and_non_structured_tool_rejection() -> None:
    def slow_sync(**kwargs: Any) -> str:
        _ = kwargs
        time.sleep(0.2)
        return "sync-done"

    def fast_sync(**kwargs: Any) -> str:
        _ = kwargs
        return "sync-fast"

    slow_tool = StructuredTool(
        name="slow",
        description="slow sync tool",
        args_schema={"type": "object", "properties": {}},
        func=slow_sync,
    )
    fast_tool = StructuredTool(
        name="fast",
        description="fast sync tool",
        args_schema={"type": "object", "properties": {}},
        func=fast_sync,
    )
    config = _http_server(
        "sync",
        timeout_seconds=0.03,
        tool_declarations={
            "slow": {"side_effect": False, "required_scopes": []},
            "fast": {"side_effect": False, "required_scopes": []},
        },
    )
    provider = McpToolProvider(
        [config],
        adapter_factory=_single_adapter_factory(FakeAdapter([slow_tool, fast_tool])),
    )
    tools = asyncio.run(provider.get_tools())
    registry = ToolRegistry(tools, default_timeout_seconds=2.0)

    tool_map = {tool.name: tool for tool in tools}
    with pytest.raises(LLMTimeoutError):
        tool_map["sync__slow"].invoke({})
    with pytest.raises(LLMTimeoutError):
        asyncio.run(tool_map["sync__slow"].ainvoke({}))

    sync_timeout = registry.invoke("sync__slow", {})
    assert sync_timeout.is_error is True
    assert sync_timeout.error_category is LLMErrorCategory.TIMEOUT
    assert sync_timeout.retryable is True
    async_timeout = asyncio.run(registry.ainvoke("sync__slow", {}))
    assert async_timeout.is_error is True
    assert async_timeout.error_category is LLMErrorCategory.TIMEOUT
    assert registry.invoke("sync__fast", {}).content == "sync-fast"

    class _PlainTool(BaseTool):
        name: str = "plain"
        description: str = "plain tool"

        def _run(self, query: str = "") -> str:
            return f"plain:{query}"

    plain_provider = McpToolProvider(
        [_http_server("plain")],
        adapter_factory=_single_adapter_factory(FakeAdapter([_PlainTool()])),
    )
    with pytest.raises(LLMMcpError) as plain_exc:
        asyncio.run(plain_provider.get_tools())
    assert "StructuredTool" in str(plain_exc.value)
    assert plain_exc.value.context == {
        "server_id": "plain",
        "tool_name": "plain",
    }


def test_build_fastmcp_transport_and_adapter_factories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    class _FakeStdio:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(("stdio", kwargs))

    class _FakeHttp:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(("http", kwargs))

    class _FakeSSE:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(("sse", kwargs))

    monkeypatch.setattr(
        "maple.llm.mcp.provider._import_fastmcp_transports",
        lambda: (_FakeStdio, _FakeHttp, _FakeSSE),
    )

    stdio_config = _stdio_server(
        "local",
        args=("--flag", "v"),
        env={"TOKEN": "stdio-secret"},
        cwd="/tmp/work",
    )
    build_fastmcp_transport(stdio_config)
    kind, kwargs = captured[-1]
    assert kind == "stdio"
    assert kwargs == {
        "command": "python",
        "args": ["--flag", "v"],
        "keep_alive": False,
        "env": {"TOKEN": "stdio-secret"},
        "cwd": "/tmp/work",
    }

    build_fastmcp_transport(_stdio_server("plain"))
    kind, kwargs = captured[-1]
    assert kind == "stdio"
    assert kwargs == {"command": "python", "args": ["server.py"], "keep_alive": False}

    http_config = _http_server(
        "remote",
        headers={"Authorization": "Bearer http-secret", "X-Trace": "v"},
    )
    build_fastmcp_transport(http_config)
    kind, kwargs = captured[-1]
    assert kind == "http"
    assert kwargs == {
        "url": "https://mcp.example.invalid/mcp",
        "headers": {"Authorization": "Bearer http-secret", "X-Trace": "v"},
    }

    build_fastmcp_transport(_http_server("sse", transport="sse", url="https://mcp.example.invalid/sse"))
    kind, kwargs = captured[-1]
    assert kind == "sse"
    assert kwargs == {"url": "https://mcp.example.invalid/sse"}

    class _Exploding:
        def __init__(self, **kwargs: Any) -> None:
            _ = kwargs
            raise RuntimeError("secret transport setup detail")

    monkeypatch.setattr(
        "maple.llm.mcp.provider._import_fastmcp_transports",
        lambda: (_Exploding, _FakeHttp, _FakeSSE),
    )
    with pytest.raises(LLMMcpError) as excinfo:
        build_fastmcp_transport(_stdio_server("bad"))
    assert "secret transport setup detail" not in str(excinfo.value)
    assert "RuntimeError" in str(excinfo.value)
    assert excinfo.value.context["server_id"] == "bad"

    monkeypatch.setattr(
        "maple.llm.mcp.provider._import_fastmcp_transports",
        lambda: (_ for _ in ()).throw(ImportError("No module named 'fastmcp'")),
    )
    with pytest.raises(LLMMissingDependencyError) as missing_exc:
        build_fastmcp_transport(_stdio_server("nodep"))
    assert missing_exc.value.context["server_id"] == "nodep"
    assert "fastmcp" in str(missing_exc.value)

    adapter_instances: list[Any] = []

    class _FakeAdapterClass:
        def __init__(self, target: Any) -> None:
            self.target = target
            adapter_instances.append(self)

    sentinel_transport = object()
    monkeypatch.setattr("maple.llm.mcp.provider._import_mcp_adapter", lambda: _FakeAdapterClass)
    monkeypatch.setattr(
        "maple.llm.mcp.provider.build_fastmcp_transport",
        lambda config: sentinel_transport if config.server_id == "ok" else (_ for _ in ()).throw(LLMConfigurationError("bad")),
    )
    adapter = build_mcp_adapter(_http_server("ok"))
    assert isinstance(adapter, _FakeAdapterClass)
    assert adapter.target is sentinel_transport
    assert adapter_instances[-1] is adapter
    with pytest.raises(LLMConfigurationError):
        build_mcp_adapter(_http_server("bad"))

    monkeypatch.setattr(
        "maple.llm.mcp.provider._import_mcp_adapter",
        lambda: (_ for _ in ()).throw(ModuleNotFoundError("No module named 'fastmcp'", name="fastmcp")),
    )
    with pytest.raises(LLMMissingDependencyError) as adapter_missing:
        build_mcp_adapter(_http_server("ok"))
    assert "uv sync --extra mcp" in str(adapter_missing.value)

    monkeypatch.setattr("maple.llm.mcp.provider._import_mcp_adapter", lambda: _FakeAdapterClass)
    monkeypatch.setattr(
        "maple.llm.mcp.provider.build_fastmcp_transport",
        lambda config: (_ for _ in ()).throw(RuntimeError("secret adapter target")),
    )
    with pytest.raises(LLMMcpError) as adapter_error:
        build_mcp_adapter(_http_server("ok"))
    assert "secret adapter target" not in str(adapter_error.value)
    assert adapter_error.value.context["server_id"] == "ok"


def test_provider_tracing_span_is_safe(monkeypatch: pytest.MonkeyPatch) -> None:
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
            "errors": [],
        }
        records.append(record)

        class _Obs:
            def update(self, **kw: Any) -> None:
                record["updates"].append(kw)

        try:
            yield _Obs()
        except BaseException as exc:
            record["errors"].append(type(exc).__name__)
            raise

    monkeypatch.setattr("maple.llm.mcp.provider.trace", _fake_trace)
    config = _http_server(
        "remote",
        headers={"Authorization": "Bearer trace-secret"},
        timeout_seconds=1.0,
    )
    provider = McpToolProvider(
        [config, _http_server("off", enabled=False)],
        adapter_factory=lambda server: FakeAdapter([_make_mcp_tool("echo")]),
    )
    tools = asyncio.run(provider.get_tools())
    assert [tool.name for tool in tools] == ["remote__echo"]
    assert len(records) == 1
    record = records[0]
    assert record["name"] == "mcp.list_tools"
    assert record["input"] == {"server_id": "remote", "transport": "http"}
    assert record["metadata"] == {
        "operation": "mcp.list_tools",
        "server_id": "remote",
        "transport": "http",
    }
    assert record["updates"][-1]["output"] == {"status": "success", "tool_count": 1}
    assert "trace-secret" not in str(record)
    assert "mcp.example.invalid" not in str(record)

    failing_provider = McpToolProvider(
        [_http_server("failing", timeout_seconds=1.0)],
        adapter_factory=_single_adapter_factory(
            FailingAdapter(ConnectionError("secret connection detail"))
        ),
    )
    with pytest.raises(LLMMcpConnectionError):
        asyncio.run(failing_provider.get_tools())
    failure_record = records[-1]
    assert failure_record["errors"] == ["LLMMcpConnectionError"]
    assert failure_record["input"] == {
        "server_id": "failing",
        "transport": "http",
    }
    assert "secret" not in str(failure_record)


def test_mcp_tools_integrate_with_agent_sync_async_and_approval() -> None:
    search_calls: list[dict[str, Any]] = []
    write_calls: list[dict[str, Any]] = []
    search = _make_mcp_tool(
        "search",
        result=lambda **kwargs: (
            [{"type": "text", "text": f"found:{kwargs['query']}"}],
            None,
        ),
        calls=search_calls,
    )
    write = _make_mcp_tool("write", calls=write_calls)
    config = _http_server(
        "remote",
        tool_declarations={
            "search": {"side_effect": False, "required_scopes": []},
        },
    )
    provider = McpToolProvider(
        [config],
        adapter_factory=_single_adapter_factory(FakeAdapter([search, write])),
    )
    tools = asyncio.run(provider.get_tools())
    registry = ToolRegistry(tools)

    sync_model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[
                    {"name": "remote__search", "args": {"query": "book"}, "id": "s1"}
                ],
                finish_reason="tool_calls",
            ),
            make_ai_message("sync done", finish_reason="stop"),
        ]
    )
    sync_service = AgentService(system_prompt="sys", tools=registry, llm=sync_model)
    sync_response = sync_service.run(ChatRequest(prompt="find book"))
    assert sync_response.status == "completed"
    assert sync_response.content == "sync done"
    assert search_calls == [{"query": "book"}]
    assert len(sync_response.tool_calls) == 1
    record = sync_response.tool_calls[0]
    assert record.tool_name == "remote__search"
    assert record.status == "success"
    assert record.result_summary == "found:book"

    async_model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[
                    {"name": "remote__search", "args": {"query": "async"}, "id": "s2"}
                ],
                finish_reason="tool_calls",
            ),
            make_ai_message("async done", finish_reason="stop"),
        ]
    )
    async_service = AgentService(system_prompt="sys", tools=registry, llm=async_model)
    async_response = asyncio.run(
        async_service.arun(ChatRequest(prompt="find async"))
    )
    assert async_response.status == "completed"
    assert async_response.content == "async done"
    assert search_calls[-1] == {"query": "async"}

    approval_model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[
                    {"name": "remote__write", "args": {"query": "x"}, "id": "w1"}
                ],
                finish_reason="tool_calls",
            ),
            make_ai_message("approved done", finish_reason="stop"),
        ]
    )
    approval_service = AgentService(
        system_prompt="sys",
        tools=registry,
        llm=approval_model,
        session_store=InMemorySessionStore(),
    )
    waiting = approval_service.run(ChatRequest(prompt="write"), session_id="agent-1")
    assert waiting.status == "awaiting_approval"
    assert write_calls == []
    assert [item.tool_call_id for item in waiting.pending_approvals] == ["w1"]

    resumed = approval_service.resume(
        "agent-1",
        [ApprovalDecision(tool_call_id="w1", decision="approve")],
    )
    assert resumed.status == "completed"
    assert resumed.content == "approved done"
    assert write_calls == [{"query": "x"}]

    before_async_write = len(write_calls)
    async_write_model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[
                    {"name": "remote__write", "args": {"query": "async-write"}, "id": "w2"}
                ],
                finish_reason="tool_calls",
            ),
            make_ai_message("rejected done", finish_reason="stop"),
        ]
    )
    async_approval_service = AgentService(
        system_prompt="sys",
        tools=registry,
        llm=async_write_model,
        session_store=InMemorySessionStore(),
    )

    async def _async_approval() -> None:
        waiting_async = await async_approval_service.arun(
            ChatRequest(prompt="write async"), session_id="agent-async-1"
        )
        assert waiting_async.status == "awaiting_approval"
        assert len(write_calls) == before_async_write
        assert [item.tool_call_id for item in waiting_async.pending_approvals] == ["w2"]
        rejected = await async_approval_service.aresume(
            "agent-async-1",
            [
                ApprovalDecision(
                    tool_call_id="w2", decision="reject", reason="not allowed"
                )
            ],
        )
        assert rejected.status == "completed"
        assert rejected.content == "rejected done"
        assert rejected.tool_calls[0].status == "rejected"
        assert rejected.tool_calls[0].error_category is LLMErrorCategory.APPROVAL
        assert len(write_calls) == before_async_write

    asyncio.run(_async_approval())


@pytest.mark.skipif(
    not FASTMCP_AVAILABLE,
    reason=_FASTMCP_SKIP_REASON or "MCP 可选依赖不可用",
)
def test_real_langchain_mcp_adapter_end_to_end() -> None:
    from fastmcp import FastMCP  # type: ignore[import-not-found]
    from langchain.mcp import MCPAdapter  # type: ignore[import-not-found]

    server = FastMCP("maple-real-test")

    @server.tool
    def echo(query: str) -> str:
        """Echo query."""
        return f"echo-{query}"

    @server.tool
    def risky() -> str:
        """Potentially risky tool."""
        return "ran"

    @server.tool
    def fail(query: str) -> str:
        """Always fail on the server."""
        raise ValueError(f"server failure secret {query}")

    config = _http_server(
        "real",
        tool_declarations={
            "echo": {"side_effect": False, "required_scopes": []},
            "fail": {"side_effect": False, "required_scopes": []},
        },
    )
    provider = McpToolProvider(
        [config],
        adapter_factory=lambda server_config: MCPAdapter(server),
    )
    tools = asyncio.run(provider.get_tools())
    assert [tool.name for tool in tools] == ["real__echo", "real__risky", "real__fail"]
    registry = ToolRegistry(tools, default_timeout_seconds=5.0)
    assert registry.requires_approval("real__echo") is False
    assert registry.requires_approval("real__risky") is True

    sync_result = registry.invoke("real__echo", {"query": "sync"}, tool_call_id="c1")
    assert sync_result.is_error is False
    assert sync_result.content == "echo-sync"

    async_result = asyncio.run(
        registry.ainvoke("real__echo", {"query": "async"}, tool_call_id="c2")
    )
    assert async_result.is_error is False
    assert async_result.content == "echo-async"

    failed_result = registry.invoke("real__fail", {"query": "x"}, tool_call_id="c3")
    assert failed_result.is_error is True
    assert failed_result.error_category is LLMErrorCategory.TOOL
    assert "secret" not in failed_result.content

    model = ScriptedChatModel(
        responses=[
            make_ai_message(
                "",
                tool_calls=[
                    {"name": "real__echo", "args": {"query": "agent"}, "id": "a1"}
                ],
                finish_reason="tool_calls",
            ),
            make_ai_message("real done", finish_reason="stop"),
        ]
    )
    service = AgentService(system_prompt="sys", tools=registry, llm=model)
    response = service.run(ChatRequest(prompt="call real mcp tool"))
    assert response.status == "completed"
    assert response.content == "real done"
    assert response.tool_calls[0].status == "success"
    assert response.tool_calls[0].result_summary == "echo-agent"


@pytest.mark.skipif(
    not FASTMCP_AVAILABLE,
    reason=_FASTMCP_SKIP_REASON or "MCP 可选依赖不可用",
)
def test_real_fastmcp_transports_and_adapter_factory() -> None:
    from fastmcp.client.transports import (  # type: ignore[import-not-found]
        SSETransport,
        StdioTransport,
        StreamableHttpTransport,
    )
    from langchain.mcp import MCPAdapter  # type: ignore[import-not-found]

    stdio = build_fastmcp_transport(
        _stdio_server(
            "real",
            args=["-m", "demo"],
            env={"TOKEN": "stdio-secret"},
            cwd=".",
        )
    )
    assert isinstance(stdio, StdioTransport)
    assert "stdio-secret" not in repr(stdio)

    http = build_fastmcp_transport(
        _http_server("remote", headers={"Authorization": "Bearer http-secret"})
    )
    assert isinstance(http, StreamableHttpTransport)
    assert "http-secret" not in repr(http)

    sse = build_fastmcp_transport(
        _http_server("sse", transport="sse", url="https://mcp.example.invalid/sse")
    )
    assert isinstance(sse, SSETransport)

    adapter = build_mcp_adapter(_http_server("remote"))
    assert isinstance(adapter, MCPAdapter)
