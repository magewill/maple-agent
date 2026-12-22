from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol, TypeVar, cast

from langchain_core.tools import BaseTool, StructuredTool, ToolException

from ..contracts import ToolDeclaration
from ..errors import (
    LLMConfigurationError,
    LLMError,
    LLMMcpConnectionError,
    LLMMcpError,
    LLMMissingDependencyError,
    LLMTimeoutError,
)
from ..tools.registry import declare_tool
from ..tracing import trace
from .contracts import (
    McpServerConfig,
    McpSettings,
    McpTransport,
    normalize_mcp_tool_name,
)

MCP_METADATA_KEY = "maple_mcp"
_MAX_SYNC_BRIDGE_THREADS = 16
_SYNC_BRIDGE_SLOTS = threading.BoundedSemaphore(_MAX_SYNC_BRIDGE_THREADS)
T = TypeVar("T")


class McpAdapter(Protocol):
    """MCP 适配器最小协议；官方 `langchain.mcp.MCPAdapter` 满足此协议。

    适配器必须按发现/调用生命周期自行管理连接；返回工具须为 `StructuredTool`。
    """

    async def list_tools(self) -> Sequence[BaseTool]: ...


McpAdapterFactory = Callable[[McpServerConfig], McpAdapter]


def _missing_dependency_error(
    exc: BaseException, server_id: str
) -> LLMMissingDependencyError:
    missing = getattr(exc, "name", None) or "fastmcp"
    return LLMMissingDependencyError(
        f"MCP 功能需要可选依赖 {missing}（请安装 langchain[mcp]，例如执行 uv sync --extra mcp）",
        context={"dependency": str(missing), "server_id": server_id},
    )


def _import_mcp_adapter() -> Any:
    from langchain.mcp import MCPAdapter

    return MCPAdapter


def _import_fastmcp_transports() -> tuple[Any, Any, Any]:
    from fastmcp.client.transports import (  # type: ignore[import-not-found]
        SSETransport,
        StdioTransport,
        StreamableHttpTransport,
    )

    return StdioTransport, StreamableHttpTransport, SSETransport


def build_fastmcp_transport(config: McpServerConfig) -> Any:
    """按服务端配置懒加载构造 FastMCP 传输对象；缺少依赖映射为类型化错误。"""
    try:
        stdio_cls, http_cls, sse_cls = _import_fastmcp_transports()
    except ImportError as exc:
        raise _missing_dependency_error(exc, config.server_id) from exc
    try:
        if config.transport is McpTransport.STDIO:
            if config.command is None:
                raise LLMConfigurationError(
                    f"MCP 服务 {config.server_id} 的 stdio 传输缺少 command"
                )
            kwargs: dict[str, Any] = {
                "command": config.command,
                "args": list(config.args),
                "keep_alive": False,
            }
            if config.env:
                kwargs["env"] = {
                    key: value.get_secret_value()
                    for key, value in config.env.items()
                }
            if config.cwd is not None:
                kwargs["cwd"] = config.cwd
            return stdio_cls(**kwargs)
        if config.url is None:
            raise LLMConfigurationError(
                f"MCP 服务 {config.server_id} 的 {config.transport.value} 传输缺少 url"
            )
        headers = {
            key: value.get_secret_value()
            for key, value in config.headers.items()
        }
        http_kwargs: dict[str, Any] = {"url": config.url}
        if headers:
            http_kwargs["headers"] = headers
        if config.transport is McpTransport.HTTP:
            return http_cls(**http_kwargs)
        return sse_cls(**http_kwargs)
    except LLMError:
        raise
    except Exception as exc:  # noqa: BLE001 传输构造异常统一脱敏
        raise LLMMcpError(
            f"MCP 服务 {config.server_id} 传输初始化失败: {type(exc).__name__}",
            context={"server_id": config.server_id},
        ) from exc


def build_mcp_adapter(config: McpServerConfig) -> McpAdapter:
    """按配置懒加载构造官方 `langchain.mcp.MCPAdapter`，返回最小协议类型。"""
    try:
        adapter_cls = _import_mcp_adapter()
        transport = build_fastmcp_transport(config)
        adapter = adapter_cls(transport)
    except LLMError:
        raise
    except ImportError as exc:
        raise _missing_dependency_error(exc, config.server_id) from exc
    except Exception as exc:  # noqa: BLE001 适配器初始化异常统一脱敏
        raise LLMMcpError(
            f"MCP 服务 {config.server_id} 适配器初始化失败: {type(exc).__name__}",
            context={"server_id": config.server_id},
        ) from exc
    return cast(McpAdapter, adapter)


def _root_causes(exc: BaseException) -> list[BaseException]:
    causes: list[BaseException] = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen and len(causes) < 8:
        causes.append(current)
        seen.add(id(current))
        next_cause: BaseException | None = current.__cause__
        if next_cause is None and not current.__suppress_context__:
            next_cause = current.__context__
        current = next_cause
    return causes


def _map_discovery_exception(
    exc: Exception, config: McpServerConfig
) -> LLMError:
    if isinstance(exc, LLMError):
        return exc
    for cause in _root_causes(exc):
        if isinstance(cause, TimeoutError):
            return LLMTimeoutError(
                f"MCP 服务 {config.server_id} 工具发现超时",
                context={"server_id": config.server_id},
            )
        if isinstance(cause, ConnectionError):
            return LLMMcpConnectionError(
                f"MCP 服务 {config.server_id} 无法连接",
                context={"server_id": config.server_id},
            )
        if isinstance(cause, ImportError):
            return _missing_dependency_error(cause, config.server_id)
    return LLMMcpError(
        f"MCP 服务 {config.server_id} 工具发现失败: {type(exc).__name__}",
        context={"server_id": config.server_id},
    )


def _read_only_hint(tool: BaseTool) -> bool:
    """读取官方 `langchain.mcp` 工具元数据中的只读 annotation。"""
    metadata = tool.metadata if isinstance(tool.metadata, dict) else {}
    mcp = metadata.get("mcp")
    if not isinstance(mcp, dict):
        return False
    tool_meta = mcp.get("tool")
    if not isinstance(tool_meta, dict):
        return False
    annotations = tool_meta.get("annotations")
    if not isinstance(annotations, dict):
        return False
    for key in ("readOnlyHint", "read_only_hint"):
        hint = annotations.get(key)
        if isinstance(hint, bool):
            return hint
    return False


def _declaration_for(
    tool: BaseTool, original_name: str, config: McpServerConfig
) -> ToolDeclaration:
    explicit = config.tool_declarations.get(original_name)
    if explicit is not None:
        return explicit
    if config.trust_read_only_hints and _read_only_hint(tool):
        return ToolDeclaration(side_effect=False)
    return ToolDeclaration()


def _content_blocks_to_text(value: object) -> str:
    """将 LangChain/MCP 内容块递归转换为文本，媒体块仅保留占位标记。"""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        block = value
        block_type = block.get("type")
        if block_type == "text":
            text = block.get("text")
            return text if isinstance(text, str) else ""
        if block_type in ("image", "image_url"):
            return "[image content]"
        if block_type == "audio":
            return "[audio content]"
        if block_type == "file":
            return "[file content]"
        return ""
    if isinstance(value, (list, tuple)):
        parts: list[str] = []
        for item in value:
            text = _content_blocks_to_text(item)
            if text:
                parts.append(text)
        return "\n".join(parts)
    return ""


def _json_safe(value: object) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def _normalize_mcp_result(raw: object) -> str:
    """把 MCP `(content, artifact)` 或任意工具返回值转换为模型可读字符串。"""
    content: object = raw
    artifact: object = None
    if isinstance(raw, tuple) and len(raw) == 2:
        content, artifact = raw
    text = _content_blocks_to_text(content)
    if text:
        return text
    if isinstance(artifact, dict):
        structured = artifact.get("structured_content")
        if structured is not None:
            return _json_safe(structured)
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)) and not content:
        return ""
    return _json_safe(content)


def _map_tool_call_exception(
    exc: Exception, *, config: McpServerConfig, original_name: str
) -> LLMError | None:
    """将工具调用异常映射为类型化 MCP 错误；保留服务端无 cause 的 ToolException。"""
    if isinstance(exc, LLMError):
        return None
    for cause in _root_causes(exc):
        if isinstance(cause, TimeoutError):
            return LLMTimeoutError(
                f"MCP 工具 {original_name} 调用超时",
                context={"server_id": config.server_id, "tool_name": original_name},
            )
        if isinstance(cause, ConnectionError):
            return LLMMcpConnectionError(
                f"MCP 工具 {original_name} 无法连接",
                context={"server_id": config.server_id, "tool_name": original_name},
            )
        if isinstance(cause, ImportError):
            return _missing_dependency_error(cause, config.server_id)
    if isinstance(exc, ToolException) and exc.__cause__ is not None:
        return LLMMcpError(
            f"MCP 工具 {original_name} 调用失败: {type(exc.__cause__).__name__}",
            context={"server_id": config.server_id, "tool_name": original_name},
        )
    return None


def _notify_loop(
    loop: asyncio.AbstractEventLoop,
    callback: Callable[..., None],
    *args: object,
) -> None:
    try:
        loop.call_soon_threadsafe(callback, *args)
    except RuntimeError:
        # 事件循环已关闭（例如调用方超时/退出），丢弃迟到结果。
        return


async def _run_in_daemon_thread(func: Callable[[], T]) -> T:
    """在工作线程执行同步函数，并通过独立守护线程避免阻塞事件循环。"""
    loop = asyncio.get_running_loop()
    future: asyncio.Future[T] = loop.create_future()

    def _settle(value: T | None, error: BaseException | None) -> None:
        if future.done():
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(cast(T, value))

    def _runner() -> None:
        try:
            result = func()
        except BaseException as exc:  # noqa: BLE001 跨线程转交原始异常
            _notify_loop(loop, _settle, None, exc)
        else:
            _notify_loop(loop, _settle, result, None)

    thread = threading.Thread(
        target=_runner, name="maple-mcp-sync-call", daemon=True
    )
    thread.start()
    return await future


def _run_sync_with_timeout(
    func: Callable[[], T], *, timeout: float, thread_name: str
) -> T:
    outcome: dict[str, object] = {}
    done = threading.Event()

    def _runner() -> None:
        try:
            outcome["value"] = func()
        except BaseException as exc:  # noqa: BLE001 跨线程转交原始异常
            outcome["error"] = exc
        finally:
            done.set()

    thread = threading.Thread(target=_runner, name=thread_name, daemon=True)
    thread.start()
    if not done.wait(timeout):
        raise TimeoutError(f"{thread_name} timed out")
    error = outcome.get("error")
    if error is not None:
        if isinstance(error, Exception):
            raise error
        raise LLMMcpError("MCP 工具同步调用被中断") from cast(BaseException, error)
    return cast(T, outcome.get("value"))


def _run_coroutine_sync(
    factory: Callable[[], Awaitable[T]],
    *,
    timeout: float,
) -> T:
    """在同步工具调用中桥接异步 MCP 工具；已有事件循环时使用有界守护线程。"""

    def _run() -> T:
        return asyncio.run(asyncio.wait_for(factory(), timeout=timeout))

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _run()
    if not _SYNC_BRIDGE_SLOTS.acquire(blocking=False):
        raise LLMMcpError(
            f"MCP 同步桥接并发达到上限（{_MAX_SYNC_BRIDGE_THREADS}）"
        )
    outcomes: list[T] = []
    errors: list[BaseException] = []
    done = threading.Event()

    def _runner() -> None:
        try:
            outcomes.append(_run())
        except BaseException as exc:  # noqa: BLE001 跨线程转交原始异常
            errors.append(exc)
        finally:
            done.set()
            _SYNC_BRIDGE_SLOTS.release()

    thread = threading.Thread(
        target=_runner, name="maple-mcp-sync-bridge", daemon=True
    )
    thread.start()
    if not done.wait(timeout + 0.05):
        raise TimeoutError("MCP 工具同步桥接超时")
    if errors:
        error = errors[0]
        if isinstance(error, Exception):
            raise error
        raise LLMMcpError("MCP 工具同步桥接被中断") from error
    if not outcomes:
        raise LLMMcpError("MCP 工具同步桥接未返回结果")
    return outcomes[0]


def _adapt_tool(
    raw_tool: BaseTool,
    *,
    namespaced_name: str,
    original_name: str,
    declaration: ToolDeclaration,
    config: McpServerConfig,
) -> BaseTool:
    if not isinstance(raw_tool, StructuredTool):
        raise LLMMcpError(
            f"MCP 工具 {original_name} 仅支持 StructuredTool 实现: {type(raw_tool).__name__}",
            context={
                "server_id": config.server_id,
                "tool_name": original_name,
            },
        )
    metadata: dict[str, Any] = (
        dict(raw_tool.metadata) if isinstance(raw_tool.metadata, dict) else {}
    )
    metadata[MCP_METADATA_KEY] = {
        "server_id": config.server_id,
        "original_name": original_name,
        "transport": config.transport.value,
    }
    original_func = raw_tool.func
    original_coroutine = raw_tool.coroutine
    if original_func is None and original_coroutine is None:
        raise LLMMcpError(
            f"MCP 工具 {original_name} 缺少可执行实现",
            context={
                "server_id": config.server_id,
                "tool_name": original_name,
            },
        )

    async def _async_call(**kwargs: Any) -> str:
        try:
            if original_coroutine is not None:
                raw = await asyncio.wait_for(
                    original_coroutine(**kwargs),
                    timeout=config.timeout_seconds,
                )
            else:
                assert original_func is not None
                func = original_func
                raw = await asyncio.wait_for(
                    _run_in_daemon_thread(lambda: func(**kwargs)),
                    timeout=config.timeout_seconds,
                )
        except Exception as exc:
            mapped = _map_tool_call_exception(
                exc, config=config, original_name=original_name
            )
            if mapped is not None:
                raise mapped from exc
            raise
        return _normalize_mcp_result(raw)

    def _sync_call(**kwargs: Any) -> str:
        try:
            if original_func is not None:
                func = original_func
                raw = _run_sync_with_timeout(
                    lambda: func(**kwargs),
                    timeout=config.timeout_seconds,
                    thread_name="maple-mcp-sync-tool",
                )
            else:
                assert original_coroutine is not None
                target = original_coroutine
                raw = _run_coroutine_sync(
                    lambda: target(**kwargs),
                    timeout=config.timeout_seconds,
                )
        except Exception as exc:
            mapped = _map_tool_call_exception(
                exc, config=config, original_name=original_name
            )
            if mapped is not None:
                raise mapped from exc
            raise
        return _normalize_mcp_result(raw)

    wrapped: BaseTool = StructuredTool(
        name=namespaced_name,
        description=raw_tool.description or f"MCP tool {original_name}",
        args_schema=raw_tool.args_schema,
        func=_sync_call,
        coroutine=_async_call,
        metadata=metadata,
        tags=raw_tool.tags,
        return_direct=raw_tool.return_direct,
        verbose=raw_tool.verbose,
        extras=raw_tool.extras,
    )
    return declare_tool(
        wrapped,
        side_effect=declaration.side_effect,
        required_scopes=declaration.required_scopes,
    )


class McpToolProvider:
    """MCP 工具发现与转换提供者。

    每个启用服务端通过官方 `langchain.mcp.MCPAdapter`（FastMCP 传输）发现工具，
    转换为带命名空间前缀、副作用声明与 `maple_mcp` 元数据的 LangChain 工具；
    连接在发现和每次工具调用时由适配器打开/关闭，不保持隐藏的长期连接。
    """

    def __init__(
        self,
        servers: Sequence[McpServerConfig] | McpSettings,
        *,
        adapter_factory: McpAdapterFactory | None = None,
    ) -> None:
        if isinstance(servers, McpSettings):
            configs = servers.servers
        else:
            try:
                configs = tuple(servers)
            except TypeError as exc:
                raise LLMConfigurationError(
                    "servers 必须为 McpServerConfig 序列或 McpSettings"
                ) from exc
            seen: set[str] = set()
            for config in configs:
                if not isinstance(config, McpServerConfig):
                    raise LLMConfigurationError(
                        "MCP 服务端配置必须为 McpServerConfig 实例"
                    )
                if config.server_id in seen:
                    raise LLMConfigurationError(
                        f"MCP 服务端标识重复: {config.server_id}"
                    )
                seen.add(config.server_id)
        self._servers = configs
        self._adapter_factory: McpAdapterFactory = (
            adapter_factory if adapter_factory is not None else build_mcp_adapter
        )

    @property
    def servers(self) -> tuple[McpServerConfig, ...]:
        return self._servers

    async def __aenter__(self) -> McpToolProvider:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: Any,
    ) -> None:
        _ = (exc_type, exc_value, traceback)
        await self.aclose()

    async def aclose(self) -> None:
        """释放资源；连接由适配器按调用生命周期管理，此方法保持幂等。"""
        return None

    async def get_tools(self) -> list[BaseTool]:
        """发现并转换所有启用服务端的工具，返回带声明元数据的 LangChain 工具列表。"""
        all_tools: list[BaseTool] = []
        seen_names: set[str] = set()
        for config in self._servers:
            if not config.enabled:
                continue
            server_tools = await self._load_server_tools(config)
            for tool in server_tools:
                if tool.name in seen_names:
                    raise LLMMcpError(
                        f"MCP 工具名称冲突: {tool.name}",
                        context={
                            "server_id": config.server_id,
                            "tool_name": tool.name,
                        },
                    )
                seen_names.add(tool.name)
                all_tools.append(tool)
        return all_tools

    async def _load_server_tools(
        self, config: McpServerConfig
    ) -> list[BaseTool]:
        with trace(
            "mcp.list_tools",
            input={
                "server_id": config.server_id,
                "transport": config.transport.value,
            },
            metadata={
                "operation": "mcp.list_tools",
                "server_id": config.server_id,
                "transport": config.transport.value,
            },
        ) as observation:
            try:
                timeout_seconds = config.timeout_seconds
                async with asyncio.timeout(timeout_seconds):
                    factory = self._adapter_factory
                    adapter = await _run_in_daemon_thread(
                        lambda: factory(config)
                    )
                    raw_tools = await adapter.list_tools()
                converted = self._convert_tools(config, raw_tools)
            except LLMError:
                raise
            except Exception as exc:  # noqa: BLE001 MCP 边界统一类型化映射
                raise _map_discovery_exception(exc, config) from exc
            if observation is not None:
                _ = observation.update(
                    output={
                        "status": "success",
                        "tool_count": len(converted),
                    }
                )
            return converted

    @staticmethod
    def _convert_tools(
        config: McpServerConfig, raw_tools: object
    ) -> list[BaseTool]:
        if isinstance(raw_tools, (str, bytes)):
            raise LLMMcpError(
                f"MCP 服务 {config.server_id} 返回了无效的工具列表",
                context={"server_id": config.server_id},
            )
        try:
            tool_items = list(raw_tools)  # type: ignore[arg-type]
        except TypeError as exc:
            raise LLMMcpError(
                f"MCP 服务 {config.server_id} 返回了无效的工具列表",
                context={"server_id": config.server_id},
            ) from exc
        converted: list[BaseTool] = []
        seen_names: set[str] = set()
        for item in tool_items:
            if not isinstance(item, BaseTool):
                raise LLMMcpError(
                    f"MCP 服务 {config.server_id} 返回了无效工具对象: {type(item).__name__}",
                    context={"server_id": config.server_id},
                )
            original_name = str(item.name).strip()
            if not original_name:
                raise LLMMcpError(
                    f"MCP 服务 {config.server_id} 返回了空名称工具",
                    context={"server_id": config.server_id},
                )
            if (
                config.allowed_tools is not None
                and original_name not in config.allowed_tools
            ):
                continue
            if original_name in config.denied_tools:
                continue
            namespaced = normalize_mcp_tool_name(config.server_id, original_name)
            if namespaced in seen_names:
                raise LLMMcpError(
                    f"MCP 服务 {config.server_id} 工具名规范化后冲突: {namespaced}",
                    context={
                        "server_id": config.server_id,
                        "tool_name": original_name,
                    },
                )
            seen_names.add(namespaced)
            declaration = _declaration_for(item, original_name, config)
            converted.append(
                _adapt_tool(
                    item,
                    namespaced_name=namespaced,
                    original_name=original_name,
                    declaration=declaration,
                    config=config,
                )
            )
        return converted
