# LLM 与 Agent 开发手册

本手册说明 `src/maple/llm/` 能力包的公开用法、配置项、错误语义、能力边界、已知限制与离线验证方法。实现契约见 `specs/01-agent-llm-capabilities/contracts/llm-capability-contract.md`。

包布局：`maple.llm` 的 `__init__.py` 只维护约 20 个主入口的精简 facade；契约、错误、配置、提供方、MCP 与具体工具从所属子模块导入（如 `maple.llm.contracts`、`maple.llm.errors`、`maple.llm.mcp`、`maple.llm.tools.registry`）。测试替身、通用验证执行框架与验证器通过子模块 `maple.llm.testing`、`maple.llm.verification`、`maple.llm.agent_conformance` 暴露，不增加 facade 项。新代码优先采用 OOP 设计（服务、适配器、注册表与存储以类封装并通过构造注入协作对象）；既有函数式公开契约保持不变。

## 1. 能力总览

| 能力 | 公开入口 | 说明 |
| --- | --- | --- |
| 对话 | `LLMClient`（`maple.llm.client`）/ `chat` / `achat` | OOP 服务类方法（推荐）与兼容函数入口；支持系统提示、历史与用量/结束原因元数据 |
| 流式对话 | `stream_chat` / `astream_chat` | 交付 `TextDeltaEvent` 与 `ChatCompletedEvent` |
| 结构化输出 | `chat_structured` / `achat_structured` | 按调用方 Pydantic 模式校验并返回强类型对象 |
| Agent 编排 | `AgentService.run` / `arun` / `resume` / `aresume` / `decide` / `adecide` / `stream` / `astream` | 基于 `langchain.agents.create_agent`；多轮会话、结构化输出、工具记录、迭代上限、审批中断-恢复、统一审批决定、流式事件 |
| 兼容入口 | `chat_with_tools` | 既有单次无状态 Agent 包装，返回 `ChatResponse` |
| 工具边界 | `ToolRegistry`、`declare_tool`、`ToolDeclaration`、`ToolPolicy` | 副作用声明/策略、超时、错误脱敏、结构化 `ToolResult` 与工具级追踪 |
| MCP 工具源 | `McpToolProvider`、`load_mcp_settings`、`McpAdapter`、`build_mcp_adapter` | 按配置发现 MCP 服务端（stdio/http/sse）工具并转换为带命名空间、副作用声明与安全边界的 LangChain 工具；可选依赖懒加载 |
| 提供方扩展 | `ProviderAdapter`、`ProviderRegistry`、`create_llm`、`get_provider_capabilities`、`run_provider_conformance` | 提供方注册、懒加载、能力声明与一致性检查 |
| 会话存储 | `SessionStore`、`InMemorySessionStore`、`SessionState` | 可替换的会话状态边界与进程内参考实现 |
| 可观测性 | `trace`、`build_callbacks`、`flush_tracing`、`check_tracing_auth`、`tracing_override`、`enable_tracing` | Langfuse v5 追踪抽象，无凭据自动降级；服务级/作用域级追踪开关与回调去重 |
| 测试替身 | `maple.llm.testing`：`ScriptedChatModel`、`StructuredScriptedModel`、`AlwaysToolCallChatModel`、`make_ai_message`、`make_tool_call_message`、`make_tool_calls_message`、`SlowSyncTool`、`FailingToolError` | 离线复用测试替身，覆盖工具调用消息、结构化输出、错误注入、流式与迭代上限 |
| Agent 验证器与执行框架 | `maple.llm.agent_conformance`：`AgentConformanceRunner`、`run_agent_conformance`；`maple.llm.verification`：`CheckSuite`、`run_check_suite`、`CheckResult`、`VerificationReport` | 通用能力自检与业务检查执行骨架；支持筛选/分组、耗时与失败诊断、进度回调；仅返回报告，不打印、不退出进程 |

## 2. 配置项表

配置由环境变量或 `.env` 提供（通过 `python-dotenv` 显式加载）。源码/可编辑安装优先加载仓库根 `.env`；以 wheel 安装到下游项目时，`load_env()` 从当前工作目录向上查找最近的 `.env`，未找到则视为不使用 `.env`。凭据使用 `SecretStr`，不会出现在错误、日志或追踪中。

| 环境变量 | 对应字段 | 必填 | 默认值 | 失败行为 |
| --- | --- | --- | --- | --- |
| `LLM_PROVIDER` | `LLMSettings.provider` | 否 | `openai` | 去空白转小写；空白抛 `LLMConfigurationError`；未知/不受支持提供方在模型创建/能力解析阶段抛 `LLMUnsupportedProviderError` 并列出可用提供方 |
| `LLM_MODEL` | `LLMSettings.model` | 是 | — | 缺失或空白抛 `LLMConfigurationError`，消息包含变量名 |
| `LLM_BASE_URL` | `LLMSettings.base_url` | 是 | — | 同上 |
| `LLM_API_KEY` | `LLMSettings.api_key` | 是 | — | 同上；`SecretStr` 保存，不进入错误/追踪 |
| `LLM_TIMEOUT_SECONDS` | `LLMSettings.timeout_seconds` | 否 | `30.0` | 非数值、非正数、NaN/Inf 抛 `LLMConfigurationError` 并报变量名；作为 `ChatOpenAI(timeout=...)` 传入 |
| `LLM_MAX_ITERATIONS` | `LLMSettings.default_max_iterations` | 否 | `25` | 非整数或 `< 1` 抛 `LLMConfigurationError` 并报变量名 |
| `LLM_HISTORY_MAX_MESSAGES` | `LLMSettings.history_max_messages` | 否 | `50` | 非整数或 `< 1` 抛 `LLMConfigurationError` 并报变量名 |
| `LLM_TOOL_TIMEOUT_SECONDS` | `LLMSettings.tool_timeout_seconds` | 否 | `10.0` | 非数值、非正数、NaN/Inf 抛 `LLMConfigurationError` 并报变量名 |
| `LLM_TRACE_CONTENT` | 追踪内容开关（`tracing.py` 读取） | 否 | `false` | `true`/`1`/`yes`/`on`（忽略大小写）开启内容记录并脱敏；其他值按关闭处理 |
| `MCP_SERVERS` | `McpSettings` / `McpServerConfig`（`load_mcp_settings()` 读取） | 仅使用 MCP 工具源时必填 | — | 缺失/空白/非法 JSON/校验失败抛 `LLMConfigurationError` 并报变量名；错误仅含字段路径与原因，不泄露配置值或密钥；支持对象映射或对象数组 |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | Langfuse 追踪凭据 | 否 | — | 任一缺失或 `LANGFUSE_TRACING_ENABLED=false` 时追踪退化为空操作 |
| `LANGFUSE_TRACING_ENABLED` | 追踪开关 | 否 | `true` | 值为 `false`（忽略大小写）时关闭追踪 |

`load_env()`、`load_settings()`、`get_model()`、`get_base_url()`、`get_api_key()`、`require_env()` 为 `maple.llm.config` 中的配置辅助函数（主入口 `load_env`/`load_settings` 亦在 `maple.llm` facade）；不会在模块导入期加载 `.env`。

## 3. 模型调用用法

```python
from maple.llm import (
    achat, astream_chat, achat_structured, chat, chat_structured, stream_chat,
)
from maple.llm.contracts import ChatMessage, ChatRequest

request = ChatRequest(
    prompt="总结这段需求",
    history=[ChatMessage(role="user", content="历史消息")],
    system_prompt="你是严谨的助手",
)
response = chat(request)            # ChatResponse(content, finish_reason, usage, model, provider)
response = await achat(request)     # 原生异步
for event in stream_chat(request):
    ...                              # TextDeltaEvent / ChatCompletedEvent
for event in astream_chat(request):
    ...                              # 异步事件流
```

- `ChatRequest.system_prompt` 非空时作为首条系统消息，空白值在校验阶段被拒绝；`history` 之后追加本次 `prompt`。
- `ChatResponse.usage` 仅在提供方返回计数时非空，不伪造数值；`finish_reason` 取提供方响应元数据。
- 结构化输出示例：`result = chat_structured(request, MyModel)`；返回 `MyModel` 实例。模型输出不符合模式或无法解析时抛 `LLMStructuredOutputError`（默认 `retryable=True`）。
- 提供方未声明支持结构化输出或流式时，在调用前抛 `LLMUnsupportedCapabilityError`，不会产生部分输出。
- 注入 `llm=` 假模型可直接用于测试；也可通过 `settings=` 与 `registry=` 按配置解析模型及能力声明。

推荐使用 OOP 服务类 `LLMClient`（`maple.llm.client`）：

```python
from maple.llm.client import LLMClient

client = LLMClient(llm=fake_model, callbacks=[])
response = client.chat(request)            # 或 await client.achat(request)
result = client.chat_structured(request, MyModel)
events = list(client.stream_chat(request))
async_events = [event async for event in client.astream_chat(request)]

# 短生命周期进程可自动刷新追踪；也支持 async with 与显式 client.close()
with LLMClient(llm=fake_model, enable_tracing=None) as client:
    response = client.chat(request)
```

- `LLMClient` 构造时可注入默认 `llm`、`callbacks`、`settings`、`registry`、`capabilities` 与 `enable_tracing`；方法级同名参数优先覆盖实例默认值，全部未提供时按环境配置与内置注册表解析模型。
- `enable_tracing=False` 关闭该实例所有模型调用/流式 span 与自动附加的 Langfuse 回调，但保留业务自定义回调；`None`（默认）与 `True` 按环境变量决定是否启用追踪（`True` 不强制要求凭据存在）。
- 应用层只需传入业务自定义回调，不要手动将 `build_callbacks()` 传入 `LLMClient`/`AgentService`；框架会自动附加 Langfuse 回调，并在回调中已包含 Langfuse 处理器时去重。
- 模块级 `chat`/`achat`/`chat_structured`/`achat_structured`/`stream_chat`/`astream_chat` 保留为委托默认 `LLMClient` 实例的兼容入口；签名、返回值、错误映射与追踪行为不变。
- 其他 LLM OOP 服务：`maple.llm.config.LLMConfig`（`load_env`/`require_env`/`load_settings`/`get_model`/`get_base_url`/`get_api_key`）、`maple.llm.factory.ProviderFactory`（`create_builtin_provider_registry`/`create_llm`/`get_provider_capabilities`）、`maple.llm.tracing.TracingService`（`trace`/`build_callbacks`/`flush_tracing`/`trace_*_payload` 等）、`maple.llm.conformance.ProviderConformanceRunner`（`run`）、`maple.llm.agent_conformance.AgentConformanceRunner`（`run`）、`maple.llm.verification.CheckSuite`（`run`）；对应模块级函数保留为兼容委托入口。
- 离线测试可直接复用 `maple.llm.testing` 中的替身：`ScriptedChatModel`（脚本化响应/错误/流式）、`StructuredScriptedModel`（结构化输出）、`AlwaysToolCallChatModel`（固定返回工具调用，验证 `max_iterations` 与审批循环）、`make_ai_message`、`make_tool_call_message`（单个工具调用消息）与 `make_tool_calls_message`（多工具调用消息）。新构造器要求 `name` 非空、`call_id` 非空白，`args` 仅支持映射/`BaseModel`/`None`（归一化为 `{}`），非法参数或空调用列表抛 `LLMValidationError`；缺失或空白 `id`/`call_id` 自动回退为 `call_<序号>`。
- `LLMClient` 与 `AgentService` 均支持 `with` / `async with` 上下文管理：退出时自动调用 `close()` → `flush_tracing()`（异步退出在工作线程执行刷新，不阻塞事件循环；已有业务异常时关闭失败只记录警告、不覆盖原异常）；也可显式调用 `close()`。`close()` 仅刷新全局追踪缓冲，不关闭底层模型/会话/传输资源；实例 `enable_tracing=False` 时跳过刷新。业务封装层无需重复实现关闭逻辑。

## 4. Agent 会话与审批

```python
from langchain_core.tools import tool
from maple.llm import (
    AgentService, InMemorySessionStore, ToolPolicy, declare_tool,
)
from maple.llm.contracts import ChatRequest

@tool
def lookup_record(record_id: str) -> str:
    """只读查询记录。"""
    return f"record:{record_id}"

@tool
def mutate_record(record_id: str, value: str) -> str:
    """修改记录（副作用工具，需审批）。"""
    return f"updated:{record_id}={value}"

declare_tool(lookup_record, side_effect=False, required_scopes=("record:read",))
declare_tool(mutate_record, side_effect=True, required_scopes=("record:write",))

# 标准装配：直接用 AgentService 组合工具、策略、超时、会话、回调与追踪开关；
# 不要在这里重复传入 build_callbacks()，框架会自动附加并去重 Langfuse 回调。
service = AgentService(
    system_prompt="你是严谨的助手",
    tools=[lookup_record, mutate_record],
    tool_policy=ToolPolicy(
        allowed_tools=frozenset({"lookup_record", "mutate_record"}),
        granted_scopes=frozenset({"record:read", "record:write"}),
    ),
    session_store=InMemorySessionStore(),
    callbacks=[],                    # 仅传入业务自定义回调
    response_model=None,             # 可选 Pydantic 模式
    max_iterations=25,
    history_max_messages=50,
    tool_timeout_seconds=10.0,
    enable_tracing=None,             # False 关闭本实例追踪；None/True 按环境开关
)

result = service.run(ChatRequest(prompt="查询并更新记录 R1"), session_id="user-1")
if result.status == "awaiting_approval":
    # 便捷 API：统一批准或拒绝全部待审批项；仍可改用 resume/aresume 逐项决定
    result = service.decide("user-1", result, approve=True)
    # result = service.decide("user-1", result, approve=False, reason="not allowed")
    # result = await service.adecide("user-1", result, approve=True)

# 生命周期上下文：退出时自动 flush_tracing()；也支持 async with 与显式 close()
with AgentService(system_prompt="你是严谨的助手", tools=[lookup_record]) as scoped:
    result = scoped.run(ChatRequest(prompt="查询记录 R1"))
```

- **标准装配**：`AgentService` 已直接支持 `tools`、`tool_policy`、`tool_timeout_seconds`、`settings`、`session_store`、`callbacks`、`max_iterations` 与 `enable_tracing`，业务侧直接组装即可，无需额外 Runtime 包装层。
- **唯一 Agent 构造入口**：`AgentService` 内部只调用 `langchain.agents.create_agent`，系统提示通过 `system_prompt` 参数传入。
- **会话**：提供 `session_id` 时，同一会话连续调用保留先前对话与工具结果；不同会话隔离；不提供 `session_id` 时保持单次无状态。每轮结束按 `history_max_messages` 以“消息/工具调用组”为原子块裁剪最旧历史，保留当前轮输入及工具调用与结果配对。
- **响应**：`AgentResponse` 包含 `content`、`status`（`completed`/`awaiting_approval`）、`session_id`、`tool_calls`（工具名、调用标识、参数摘要、状态、结果摘要、错误类别、耗时）、`pending_approvals`、`structured_output`、`finish_reason`、`usage`、`model`、`provider`。`usage` 仅聚合本次运行新生成消息。
- **结构化输出**：构造 `AgentService` 时传入 `response_model=SomeModel`，成功时 `response.structured_output` 为经校验的实例；失败抛 `LLMStructuredOutputError`。
- **迭代上限**：`max_iterations` 映射为 `recursion_limit`；超限抛 `LLMAgentLimitError`，不覆盖既有会话状态，会话可继续用于后续新请求。
- **副作用审批（中断-恢复）**：
  - 未声明副作用的工具默认按潜在副作用处理（`side_effect=True`）；`run`/`arun` 命中需审批工具时在工具执行前暂停，返回 `status="awaiting_approval"` 与 `pending_approvals`（工具名、调用标识、参数摘要）。
  - 调用方通过 `resume(session_id, decisions)` / `aresume(...)` 恢复；审批决定必须与待审批项按 `tool_call_id` 一一对应，批准后同一次调用仅执行一次；拒绝后工具不执行、记录状态为 `rejected` 并由模型继续生成回复。
  - 便捷 API：`ApprovalDecision.for_pending(pending_approvals, approve=..., reason=...)` 生成统一决定列表；`AgentService.decide(session_id, response, approve=..., reason=...)` 与 `async adecide(...)` 校验 `response.status == "awaiting_approval"`、`pending_approvals` 非空且 `response.session_id`（非空时）与传入 `session_id` 一致，再委托既有 `resume`/`aresume`，不绕过并发锁、审批校验与幂等保护。
  - 不提供并行同步审批回调 API；恢复后若再次命中新的副作用工具会再次返回 `awaiting_approval`。
  - 未提供 `session_id` 的副作用工具运行无法暂停恢复，会抛出 `LLMApprovalRequiredError`。
- **并发**：同一 `AgentService` 实例对同一 `session_id` 已有进行中的调用，或会话存在待审批项时再发起新 `run`，抛 `LLMSessionError`。不同会话互不影响。
- **流式**：`service.stream(...)` / `service.astream(...)` 产出 `TextDeltaEvent`、`ToolStartEvent`、`ToolResultEvent`、`ApprovalRequiredEvent`、`AgentCompletedEvent`；审批中断时输出 `ApprovalRequiredEvent` 并结束该次流（不输出完成事件），恢复使用 `resume`/`aresume`。取消时以 `LLMCancelledError` 终止并清理资源。
- **追踪开关**：`enable_tracing=False` 在本次服务运行期间关闭内部 `agent.run`/`agent.resume`/`agent.stream`/`chat`/`tool_call` span 与 Langfuse 回调，业务自定义回调仍保留；流式生成器仅在内部迭代步骤持有覆盖，不会在暂停 `yield` 期间泄漏给调用方上下文。
- **兼容入口**：`chat_with_tools(request, system_prompt, tools=..., llm=..., callbacks=..., max_iterations=..., enable_tracing=...)` 委托 `AgentService` 执行单次无状态运行并返回 `ChatResponse`；若运行停在等待审批，抛 `LLMApprovalRequiredError`。

## 5. 工具安全边界

```python
from maple.llm import ToolPolicy, ToolRegistry, declare_tool

@tool
def my_tool(key: str) -> str:
    """工具描述。"""
    return f"value:{key}"

declare_tool(my_tool, side_effect=False, required_scopes=())  # 只读工具显式声明
registry = ToolRegistry([my_tool], default_timeout_seconds=10.0, policy=ToolPolicy())
result = registry.invoke("my_tool", {"key": "k"}, tool_call_id="c1")
```

- **声明优先级**：`register(tool, declaration=...)` 显式声明 > `declare_tool` 写入的元数据声明 > 默认 `ToolDeclaration()`（`side_effect=True`，按潜在副作用处理）。
- **策略**：`ToolPolicy` 的 `allowed_tools`、`denied_tools` 与 `granted_scopes` 在工具提供给 Agent 前和直接调用前校验；被禁止或授权范围不足的工具不提供给 Agent，直接调用抛 `LLMToolPermissionError`。推荐以 `frozenset` 构造集合（如 `ToolPolicy(allowed_tools=frozenset({"lookup_record"}), granted_scopes=frozenset({"record:read"}))`）；框架不内置业务 scope 常量，由业务方按领域命名。
- **副作用直接调用保护**：公共 `ToolRegistry.invoke/ainvoke` 不接受审批参数，直接调用 `side_effect=True` 工具始终抛 `LLMToolPermissionError`；副作用工具只能通过 `AgentService` 的中断-恢复审批流程经内部工具中间件执行。中间件要求工具调用名与注册名精确匹配，并为未知工具/策略/审批错误返回结构化错误结果。
- **错误与脱敏**：未知工具抛 `LLMToolNotFoundError`；重复注册抛 `LLMDuplicateToolError`。参数校验失败、超时、执行异常转为 `ToolResult(is_error=True, error_category=...)`，内容为安全模板消息（如 `工具 X 执行失败`/`工具 X 执行超时`），不包含原始异常文本、内部路径或密钥。
- **超时**：同步调用在受限于每注册表 16 个守护线程配额的独立线程中执行并等待；超时后调用方立即收到超时结果，但 Python 无法强杀已启动线程，后台守护线程可能继续运行至结束（并发有界且不阻塞进程退出）。异步 `ainvoke` 使用 `asyncio.wait_for` 可取消协程，取消返回 `LLMCancelledError`。
- **应用工具声明**：框架不内置业务工具；使用方为只读工具调用 `declare_tool(..., side_effect=False)`，为产生副作用的工具保留默认或显式 `side_effect=True`，并经 `ToolPolicy` 收窄可用工具与授权范围。
- **不可信数据**：工具输出仅作为数据回传给模型/调用方，不改变系统提示、工具权限或执行策略。

## 6. MCP 工具源

MCP 工具适配基于 LangChain 官方 `langchain.mcp.MCPAdapter`（beta）与 FastMCP 传输实现，`src/maple/llm/mcp/` 独立封装配置、连接工厂、工具转换与错误映射。未启用 MCP 时不导入可选依赖，不影响其他能力。

- **可选依赖**：真实 MCP 服务端接入需要执行 `uv sync --extra mcp`（安装 `langchain[mcp]`，即 `fastmcp>=4.0.11` 及其传递依赖）；依赖已在 `pyproject.toml` 的 `mcp` extra 与 `uv.lock` 中声明，默认基础依赖最小版本不变。缺少依赖时构造真实连接工厂/适配器抛 `LLMMissingDependencyError`（消息包含缺失依赖名与 `uv sync --extra mcp` 提示），不会在模块导入期失败；自定义 `adapter_factory` 不依赖 FastMCP。
- **Beta 说明**：首次导入 `langchain.mcp` 会发出 `LangChainBetaWarning`；其 API 可能变化，升级 LangChain 后需运行真实集成测试回归。新增 MCP extra 依赖（44 个包）的许可证与 OSV 漏洞检查结论记录在 `specs/01-agent-llm-capabilities/changes/CR-20261222-112414.md`。

### 6.1 配置

`MCP_SERVERS` 为 JSON 字符串，支持两种形态：

```json
{
  "local": {
    "transport": "stdio",
    "command": "python",
    "args": ["-m", "my_mcp_server"],
    "env": {"MCP_TOKEN": "secret"},
    "allowed_tools": ["search"],
    "tool_declarations": {
      "search": {"side_effect": false, "required_scopes": ["docs:read"]}
    }
  },
  "remote": {
    "transport": "http",
    "url": "https://mcp.example.com/mcp",
    "headers": {"Authorization": "Bearer secret"},
    "timeout_seconds": 30.0
  }
}
```

也可使用对象数组 `[{ "server_id": "remote", "transport": "http", ... }]`。`McpServerConfig` 字段：

| 字段 | 必填 / 默认 | 说明 |
| --- | --- | --- |
| `server_id` | 必填 | 服务端标识（字母数字开头，允许 `_`、`-`），用作工具名前缀；同一配置集合内不可重复 |
| `transport` | 必填 | `stdio` / `http` / `sse` |
| `enabled` | 默认 `true` | 禁用的服务端在发现阶段跳过，不构造适配器 |
| `command` / `args` / `env` / `cwd` | stdio 必填 `command`；其余可选 | stdio 子进程配置；`env` 值为 `SecretStr`（不可变映射），仅显式传递；`command`/`cwd` 去首尾空白，`args` 不允许空白项 |
| `url` / `headers` | http/sse 必填 `url` | `url` 仅允许无内嵌凭据、无空白的 `http`/`https` 地址，且必须含合法主机名与 1-65535 端口；`headers` 值为 `SecretStr`（不可变映射） |
| `timeout_seconds` | 默认 `30.0`，必须为正数（拒绝布尔值） | 服务端工具发现（含适配器工厂构造）与单次 MCP 工具调用超时 |
| `allowed_tools` / `denied_tools` | 默认不限制 / 空 | 按**原始 MCP 工具名**过滤；`denied_tools` 优先于 `allowed_tools` |
| `tool_declarations` | 默认空 | 按原始 MCP 工具名覆盖 `ToolDeclaration`（`side_effect`、`required_scopes`），不可变映射 |
| `trust_read_only_hints` | 默认 `false` | 是否信任服务端 `annotations.readOnlyHint`/`read_only_hint` 作为只读声明；默认不信任，未显式声明的 MCP 工具按副作用处理 |

校验规则：未知字段被拒绝（`extra="forbid"`）；`stdio` 必须提供 `command` 且不能提供 `url`/`headers`；`http`/`sse` 必须提供合法 `http`/`https` `url` 且不能提供 stdio 字段；`env`/`headers` 不允许空白名称/空白值，去空白后名称冲突（如 `" A "` 与 `"A"`）报错；`tool_declarations` 键去空白后同样不得重复；`server_id`（对象映射中与键名不一致报错）/过滤名/声明名规范化去除首尾空白后不得为空；配置模型设置 `hide_input_in_errors=True`，错误与 `repr` 不包含密钥值；`env`/`headers`/`tool_declarations` 存储为不可变映射，构造后无法通过修改容器绕过校验。

### 6.2 用法与转换语义

```python
import asyncio
from maple.llm import AgentService, ToolRegistry
from maple.llm.mcp import McpToolProvider, load_mcp_settings

async def build_tools():
    async with McpToolProvider(load_mcp_settings()) as provider:
        return await provider.get_tools()

tools = asyncio.run(build_tools())
registry = ToolRegistry(tools, default_timeout_seconds=10.0)  # 可附带 ToolPolicy
service = AgentService(system_prompt="你是助手", tools=registry)
```

- **公开符号**：`McpTransport`、`McpServerConfig`、`McpSettings`、`load_mcp_settings`、`ENV_MCP_SERVERS`、`McpAdapter`（协议：`async list_tools() -> Sequence[BaseTool]`，返回工具须为 `StructuredTool`）、`McpAdapterFactory`、`build_fastmcp_transport`、`build_mcp_adapter`（返回 `McpAdapter`）、`McpToolProvider`、`normalize_mcp_tool_name`、`MCP_TOOL_NAME_MAX_LENGTH`、`MCP_METADATA_KEY`。
- **工具命名与类型**：`normalize_mcp_tool_name(server_id, tool_name)` 生成 `server_id__tool_name`，将非 `[A-Za-z0-9_-]` 字符替换为 `_`；超过 64 字符时截断并追加 8 位 sha256 稳定后缀。同一服务端内或跨服务端规范化后重名抛 `LLMMcpError`；适配器返回非 `StructuredTool` 工具时在发现阶段抛 `LLMMcpError`（不静默跳过超时/错误映射边界）。
- **声明优先级**：`config.tool_declarations[original_name]` > `trust_read_only_hints=True` 且元数据 `mcp.tool.annotations.read_only_hint`/`readOnlyHint` 为真时只读 > 默认 `ToolDeclaration()`（`side_effect=True`）。转换通过 `declare_tool` 写入声明，自动接入 `ToolRegistry` 策略、范围与 Agent 审批中断-恢复流程。
- **元数据**：转换后的工具保留原始 `mcp` 元数据，并写入 `metadata["maple_mcp"] = {"server_id", "original_name", "transport"}`；工具名、描述、JSON Schema 参数模式保留（空描述回退为 `MCP tool <original_name>`）。
- **连接生命周期**：`McpToolProvider` 不持有隐藏的长连接；`get_tools()` 通过适配器发现工具（官方适配器内部按次打开/关闭连接），工具调用时由官方适配器按次建立连接。`aclose()`/异步上下文退出为幂等空操作。任一启用服务端发现失败即快速失败抛类型化错误，不返回部分工具列表；禁用服务端不触发连接。
- **结果归一化**：MCP 工具结果（LangChain `(content, artifact)` 或同步返回值）转换为字符串：文本块按序换行拼接；图片/音频/文件块分别表示为 `[image content]`/`[audio content]`/`[file content]`（不透传 base64；官方 `langchain.mcp` 当前对 MCP 音频块抛 `NotImplementedError`，音频占位仅适用于自定义适配器）；文本为空时回退到 `artifact.structured_content` 的 JSON（保留非 ASCII 字符、按键排序）；空内容返回空字符串；字符串原样返回；其他内容 JSON 序列化。转换后的 `StructuredTool` 同时提供同步与异步入口：同步调用在无运行中事件循环的线程直接 `asyncio.run`，已有事件循环时转入有界守护桥接线程（最多 16 个并发），同步函数型工具同样经守护线程并受超时限制；异步调用走原生协程。
- **超时与错误**：MCP 工具发现（适配器工厂构造与 `list_tools()`）与单次工具调用（同步/异步、协程/同步函数）均受 `timeout_seconds` 限制（工具转换在发现返回前同步完成）。发现或调用超时抛 `LLMTimeoutError`；异常链中 `ConnectionError` 映射为 `LLMMcpConnectionError`（`retryable=True`），`ImportError` 映射为 `LLMMissingDependencyError`，带其他 cause 的官方适配器 `ToolException` 映射为 `LLMMcpError`；无 cause 的服务端 `ToolException`（如 `isError=True`）由 `ToolRegistry` 统一归为脱敏工具失败类别（`tool`）。消息仅含服务端标识/工具名与异常类型名，不含原始细节/URL/密钥。工具失败结果（`ToolResult`、`ToolMessage.artifact` 与 `tool_call` 追踪）保留错误对象的 `retryable` 标记；成功结果不得标记 `retryable=True`。
- **追踪**：每个启用服务端的工具发现产生 `mcp.list_tools` span，输入包含 `server_id`/`transport`，metadata 包含 `operation`/`server_id`/`transport`，成功时记录 `output={"status": "success", "tool_count": N}`；失败时统一 `trace` 追加 `status`/`error_category`/`retryable`。不记录 URL、请求头/环境变量或工具参数。

## 7. 提供方扩展与一致性检查

```python
from maple.llm import ProviderRegistry
from maple.llm.conformance import run_provider_conformance
from maple.llm.contracts import ProviderCapabilities
from maple.llm.factory import (
    create_builtin_provider_registry,
    get_provider_capabilities,
)
from maple.llm.provider import ProviderAdapter
```

- 新增提供方步骤：
  1. 实现 `ProviderAdapter` 协议：`capabilities`（`ProviderCapabilities`，包含 `provider_id`、`supported`、`supports_tool_calling`、`supports_structured_output`、`supports_streaming`、`supports_timeout`、`reason`、`alternative`）、`create_model(settings)` 与 `classify_error(exc)`。
  2. 通过 `ProviderRegistry.register(provider_id, loader)` 登记懒加载适配器（适配器模块在 loader 调用时才导入；`ImportError` 转为 `LLMMissingDependencyError`）。
  3. 调用 `run_provider_conformance(provider_id, registry=registry)` 验证注册/能力声明/离线模型构造/异常分类，并在本手册不支持能力表中登记任何未支持项。
- 内置提供方：`openai` 经 `langchain-openai` 接入并声明全部能力（模型构造显式传入 `timeout` 与 `max_retries=0`）；`gemini` 为已知但不受支持项。
- 新增工具来源：实现 `BaseTool`，通过 `declare_tool` 声明或 `ToolRegistry.register(..., declaration=...)` 登记，即自动获得策略、超时、审批、脱敏、结构化结果与工具级追踪能力，无需修改调用方。
- 能力声明要求：`ProviderCapabilities.supports_timeout` 必须对支持显式超时的适配器声明为 `True`（模型创建与能力解析会校验）；适配器 `capabilities` 读取异常或 `classify_error` 失败/返回非 `LLMError` 会被隔离为安全类型化错误，不穿透原始异常。

## 8. 错误语义

运行期公开边界失败均为 `LLMError` 子类，携带 `category` 与 `retryable`（数据契约模型构造校验使用 Pydantic `ValidationError`，符合宪法 X 允许的声明式校验）。错误消息经过脱敏，原始异常仅通过 `__cause__` 保留。

| 错误类 | 类别 | 默认 `retryable` | 场景 |
| --- | --- | --- | --- |
| `LLMConfigurationError` | `configuration` | `False` | 配置缺失/非法、提供方构造配置失败 |
| `LLMMissingDependencyError` | `missing_dependency` | `False` | 提供方适配器或 MCP 可选依赖缺少运行时依赖 |
| `LLMUnsupportedProviderError` / `LLMUnsupportedCapabilityError` | `unsupported_capability` | `False` | 未知/不受支持提供方（含 Gemini）或未声明能力 |
| `LLMValidationError` | `validation` | `False` | 请求、参数、审批决定校验失败 |
| `LLMAuthenticationError` | `authentication` | `False` | 认证/授权失败 |
| `LLMRateLimitError` | `rate_limit` | `True` | 限流/配额不足 |
| `LLMTimeoutError` | `timeout` | `True` | 模型或工具调用超时 |
| `LLMConnectionError` | `connection` | `True` | 连接失败 |
| `LLMServerError` | `server_error` | `True` | 服务端 5xx |
| `LLMProviderError` | `provider` | `False` | 未归类提供方失败兜底 |
| `LLMContentPolicyError` | `content_policy` | `False` | 内容策略拒绝 |
| `LLMStructuredOutputError` | `structured_output` | `True` | 结构化输出无法解析或不符合模式 |
| `LLMToolNotFoundError` / `LLMDuplicateToolError` / `LLMToolPermissionError` | `tool` | `False` | 未知工具、重复注册、策略/审批/范围禁止 |
| `LLMAgentLimitError` | `agent_limit` | `False` | 达到迭代上限 |
| `LLMApprovalRequiredError` | `approval` | `False` | 无会话标识的副作用工具运行或兼容入口遇待审批 |
| `LLMCancelledError` | `cancelled` | `False` | 调用取消 |
| `LLMSessionError` | `session` | `False` | 会话并发冲突、未知会话、无待审批/重复恢复 |
| `LLMTracingError` | `observability` | `False` | 追踪鉴权检查失败 |
| `LLMMcpError` / `LLMMcpConnectionError` | `mcp` | `False` / `True` | MCP 配置适配、工具发现或工具名冲突失败；连接失败可重试 |

工具执行失败不抛出异常，而是作为 `ToolResult(is_error=True, error_category=..., retryable=...)` 或错误 `ToolMessage` 返回，保留在 Agent 的工具记录中；`retryable` 来自原始 `LLMError.retryable`（超时与连接类错误为 `True`）。

## 9. 能力边界与不支持能力表

| 能力 / 提供方 | 状态 | 原因 / 替代方案 |
| --- | --- | --- |
| `gemini` 提供方 | 已知但不受支持 | 已安装 `langchain-gemini 0.1.1` 为空壳包无模型实现；选择时在模型创建/能力解析阶段快速失败并列出可用提供方 `openai`；使用 `openai`，或在修订宪法依赖约束后单独立项 |
| MCP 工具源 | 客户端工具发现/调用已支持（stdio/http/sse） | 需可选 extra `mcp`（`uv sync --extra mcp`）；`langchain.mcp` 为 beta；鉴权通过 `headers`/`env` 传递；详见 §6 与下方限制 |
| MCP prompts/resources、sampling/roots、MCP 服务端模式 | 不在本次范围 | 当前仅客户端工具发现与调用；服务端能力由外部 MCP 服务提供 |
| Skill 技能包机制 | 不在本次范围 | 系统提示由调用方传入 `AgentService`；后续独立功能实现 |
| HTTP/SSE/FastAPI 传输层、鉴权、限流、多租户 | 不在本次范围 | 流式/异步与同步接口可作为后续传输层复用编程接口 |
| 外部持久化会话存储（数据库/Redis） | 不在本次范围 | 提供 `SessionStore` 协议与进程内参考实现 `InMemorySessionStore`，可实现协议替换 |
| 自动重试、熔断、多模型回退、配额管理 | 不在本次范围 | OpenAI 客户端 `max_retries=0`；错误仅提供 `retryable` 标记，由调用方决定重试 |
| 多模态输入、批处理、响应缓存、子 Agent 编排、自动历史摘要 | 不在本次范围 | 会话历史采用确定性裁剪策略 |
| 流式审批恢复（resume streaming） | 不在本次范围 | 审批恢复使用非流式 `resume`/`aresume`；新运行支持 `stream`/`astream` |

**已知限制**：

- 同步工具超时无法强制终止已运行的 Python 线程（调用方及时收到超时结果，后台守护线程可能继续占用资源，但每注册表并发上限为 16 个线程）；异步路径可取消协程。
- `InMemorySessionStore` 与待审批会话 continuation 保存在进程内；服务进程重启后丢失，需要重新发起会话。
- 流式 Agent 命中审批工具时输出 `ApprovalRequiredEvent` 并结束当前流，不输出 `AgentCompletedEvent`；恢复需调用 `resume`/`aresume`。
- 默认工具声明 `side_effect=True`；仅显式 `declare_tool(..., side_effect=False)` 的只读工具可直接执行。
- MCP 工具调用按次打开/关闭适配器连接（无隐藏长连接与连接池）；同步调用通过线程/事件循环桥接运行异步 MCP 工具，超时后工作线程最多持续到 MCP 单次调用超时且无法被 Python 强制终止（受每注册表 16 线程配额与事件循环桥接 16 线程配额约束）；适配器工厂/同步函数同样在守护线程中执行，超时后线程可能继续运行至返回。
- MCP 结果仅支持文本拼接与图片/音频/文件占位摘要，不支持将 MCP 二进制内容直接透传给模型、进度通知或流式工具输出；结构化内容仅在无文本时作为 JSON 字符串回退；非 `StructuredTool` 适配器工具会被拒绝，适配器须返回 `StructuredTool`。
- MCP 服务端返回的工具描述、schema 与 annotations 均视为不可信输入；默认不信任 `read_only_hint`，建议通过 `tool_declarations` 显式声明只读工具并配合 `ToolPolicy` 收窄可用工具。

## 10. 兼容性与迁移

- **0.7.0 新增能力（向后兼容 MINOR）**：新增 `maple.llm.testing` 测试替身子模块（`ScriptedChatModel`、`StructuredScriptedModel`、`AlwaysToolCallChatModel`、`make_ai_message`、`make_tool_call_message`、`make_tool_calls_message`、`SlowSyncTool`、`FailingToolError`）；新增 `ApprovalDecision.for_pending` 与 `AgentService.decide/adecide`；新增 `tracing_override` 与 `LLMClient`/`AgentService`/`chat_with_tools` 的 `enable_tracing` 参数（`build_callbacks` 对已存在的 Langfuse 回调去重）；新增 `maple.llm.agent_conformance`（`AgentConformanceRunner`/`run_agent_conformance`）与 `maple.llm.verification`（`CheckSuite`/`run_check_suite`、`CheckResult`/`VerificationReport` 兼容别名、`safe_error_message`）及报告契约；报告新增 `duration_ms`、`error_type`、`error_category`（`LLMErrorCategory`）、`retryable`、`passed_count`、`failed_count`、`failures()`；验证器支持 `include`/`exclude`/`groups` 严格校验与配置卫生检查；`AgentService`/`LLMClient` 提供上下文管理与 `close()`（异步退出工作线程刷新、跳过 `enable_tracing=False`、关闭失败不覆盖原异常）。不新增运行时依赖，`maple.llm.__all__` 仍为 20 项，既有 `resume`/`aresume` 与调用签名不变。
- **0.2.0 命名空间迁移（破坏性）**：顶层 `llm`/`rag` 迁入 `maple.llm`/`maple.rag`；`maple.llm.__all__` 精简为 20 个主入口，错误、契约、配置细节、提供方、MCP 与具体工具从各自子模块导入（迁移对照见 README）。既有函数式调用签名（`chat`、`chat_structured`、`chat_with_tools`、`load_settings` 等）保持不变，新增字段均有默认值。
- `AgentService` 使用构造时的 `system_prompt`，`ChatRequest.system_prompt` 在 Agent 会话请求中非空时抛 `LLMValidationError`；传入既有 `ToolRegistry` 时不得同时指定 `tool_policy` 或 `tool_timeout_seconds`（应在注册表配置）。配置 `response_model` 时 `structured_output` 与 `content` 可并存（`content` 通常为空字符串）。无 `session_id` 的副作用工具调用抛 `LLMApprovalRequiredError`，需使用 `session_id` 进入中断-恢复流程。
- 错误类型收敛（宪法 Known Deviation D-1）：原先捕获 `ValueError`/`RuntimeError` 的调用方需迁移为捕获 `LLMError` 对应子类（如 `LLMValidationError`、`LLMConfigurationError`、`LLMAgentLimitError`）；原有校验消息文本保持不变。
- **0.3.0 移除演示入口与示例业务工具（破坏性）**：`maple.main`、`maple.llm.tools.{weather,order,after_sales}` 与 `pyproject.toml` 的 `[project.scripts]` 已删除，框架不再安装 `maple` 控制台命令；业务项目自行定义工具并通过 `AgentService`/`ToolRegistry` 注入，工具审批与追踪机制保持不变。
- 不修改 `src/maple/rag/` 行为；新增可选 extra `mcp`（`langchain[mcp]>=1.7.0`）并同步 `uv.lock`，默认基础依赖约束与未启用 MCP 时的运行行为保持不变；新增 MCP 公开符号均为增量导出；`ToolResult` 新增 `retryable: bool=False` 字段（既有构造方式兼容）。

## 11. 可观测性

- 所有模型调用、结构化输出、流式、Agent 运行/恢复、工具执行与 MCP 工具发现均经 `src/maple/llm/tracing.py` 上报 span：`chat`、`chat_structured`、`agent.run`、`agent.resume`、`agent.stream`、`tool_call`、`mcp.list_tools`。
- **服务生命周期与追踪刷新**：`AgentService` 与 `LLMClient` 支持 `with` / `async with` 上下文管理，正常退出或异常退出时自动调用 `close()` 刷新全局追踪缓冲（异步退出经工作线程执行）；`close()` 不关闭底层模型/会话/传输资源，实例 `enable_tracing=False` 时跳过刷新，已有业务异常时关闭失败仅记录警告而不覆盖原异常。业务封装层无需重复实现追踪刷新逻辑。
- **细粒度追踪开关**：
  - `maple.llm.tracing.tracing_override(enabled)` 是同步/异步上下文管理器：`enabled=False` 时作用域内 `is_tracing_enabled()` 返回 `False`（不创建 span、不附加回调），`enabled=None` 恢复环境开关行为；退出或异常自动还原，异步任务间互不泄漏。
  - `LLMClient(..., enable_tracing=...)`、`AgentService(..., enable_tracing=...)` 与 `chat_with_tools(..., enable_tracing=...)`：`False` 在实例执行期间关闭内部 span 与 Langfuse 回调（工具仍正常执行，业务自定义回调保留）；`None`/`True` 按环境开关决定且不强制要求凭据存在。流式生成器逐迭代维护覆盖，暂停 `yield` 期间不向调用方上下文泄漏；同步工具工作线程继承覆盖上下文。
- **回调去重与应用层约定**：`build_callbacks` 在传入回调已包含 Langfuse `CallbackHandler`（或与当前处理器为同一实例）时不再重复追加，并保持业务自定义回调顺序与行为。应用层只需传入业务自定义回调，不要手动将 `build_callbacks()` 传入 `AgentService`/`LLMClient`，框架会自动附加。
- 默认（`LLM_TRACE_CONTENT=false`）只记录安全元数据：操作类型、提供方/模型、会话/工具标识、状态、错误类别与 `retryable`、耗时、用量/计数与结果长度；不记录消息正文、工具参数或结果内容。
- 开启 `LLM_TRACE_CONTENT=true` 后记录脱敏内容：屏蔽任意非空已配置的 `LLM_API_KEY`/`LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` 值（含短值）、`scheme://user:password@host` 连接串、敏感 mapping key 与常见 `api_key=...`/`token=...` 键值模式；`AgentResponse` 与 `ApprovalRequest` 的参数/结果摘要同样在截断前脱敏。
- 追踪输出包含 `duration_ms` 与可用时的 `usage`（input/output/total tokens），工具失败记录 `retryable`；未知工具/策略错误与审批校验失败也产生对应 span。
- 未配置 Langfuse 凭据或 `LANGFUSE_TRACING_ENABLED=false` 时追踪退化为空操作；追踪 SDK 初始化/观测/刷新失败会记录标准日志并降级，不改变主流程结果与错误。
- `check_tracing_auth()` 失败抛出脱敏 `LLMTracingError`（保留原因链），示例入口对其降级继续；短生命周期进程退出前调用 `flush_tracing()`（刷新失败降级忽略）。

## 12. 验证命令

```sh
# 单元测试（离线，无需 .env/网络/真实服务）
uv run pytest tests/test_llm_*.py -q
uv run pytest tests/test_llm_testing.py -q              # 包内测试替身
uv run pytest tests/test_llm_verification.py -q         # 通用检查执行框架
uv run pytest tests/test_llm_agent_conformance.py -q    # 通用 Agent 能力验证器
uv run pytest tests/test_llm_lifecycle.py -q            # 服务生命周期与追踪刷新
uv run pytest tests/test_rag_*.py -q   # 既有 RAG 基线回归
uv run pytest -q

# 安装可选 MCP 依赖并运行真实 FastMCP 内存服务端集成用例
uv run --extra mcp pytest tests/test_llm_mcp.py -q

# 无凭据环境验证
env -u LLM_PROVIDER -u LLM_MODEL -u LLM_BASE_URL -u LLM_API_KEY \
    -u LLM_TIMEOUT_SECONDS -u LLM_MAX_ITERATIONS -u LLM_HISTORY_MAX_MESSAGES \
    -u LLM_TOOL_TIMEOUT_SECONDS -u LLM_TRACE_CONTENT -u MCP_SERVERS \
    -u LANGFUSE_PUBLIC_KEY -u LANGFUSE_SECRET_KEY -u LANGFUSE_BASE_URL \
    -u RAG_BACKEND -u RAG_EMBEDDING_DIMENSION uv run pytest -q

# 静态检查
uv run pyright
```

通用 Agent 能力验证器（下游自检可复用，仅返回报告，不打印、不退出进程）：

```python
from maple.llm import load_settings
from maple.llm.agent_conformance import AgentConformanceRunner, run_agent_conformance

# 完整自检；可按 include/exclude/groups（"offline"/"live"）筛选并传入进度回调
report = run_agent_conformance(settings=load_settings())
offline = run_agent_conformance(settings=load_settings(), groups=["offline"])
selected = AgentConformanceRunner(
    llm=your_model,
    include=["llm_client_chat", "config_and_secret_hygiene"],
    exclude=[],
    progress=lambda result: None,   # 由下游自行渲染进度
).run()
if not report.passed:
    failed = report.failed_names
    for failure in report.failures():
        # failure.error_type / failure.error_category / failure.retryable / failure.duration_ms
        ...
```

- 检查项覆盖 LLMClient（基础/异步/流式对话、结构化输出、不受支持提供方快速失败）、Agent 工具（只读调用与记录、策略收窄、异常脱敏、参数校验失败、超时 `retryable`）、审批（统一拒绝/批准一次、流式审批中断与恢复）、流式/结构化、会话记忆与跨会话隔离、`max_iterations` 上限、追踪（启用时回调与 span 创建、脱敏；未启用时降级为空操作）以及配置与密钥卫生（`config_and_secret_hygiene`：分发版本可读、provider/model/base_url 有效、api_key 在 repr/str 中脱敏、必填配置缺失抛出 `LLMConfigurationError`）。
- 检查项按 `offline`（9 项，确定性本地检查，无网关可运行）与 `live`（12 项，调用所选模型）分组；无网关 CI 可用 `groups=["offline"]` 或 `include`/`exclude` 只运行确定性检查。
- **筛选规则**：`include`/`exclude` 仅接受已知检查项名称序列（拒绝裸字符串、空白名称与未知名称并抛 `LLMValidationError`）；`exclude` 优先于 `include`；`groups` 仅接受 `"offline"`/`"live"`（未知值抛 `LLMValidationError`），三个条件为交集过滤。`include=[]` 或 `groups=[]` 产生空报告：`passed=False`、`failed_names=[]`、`failures()=[]`。`run(progress=...)` 覆盖构造时传入的进度回调。
- **配置卫生边界**：显式 `settings` 直接校验；否则尝试 `load_settings()`（会加载 `.env`）。只要存在任意 LLM 配置源（环境变量或 `.env`）但配置不完整/无效则检查失败；仅当确实没有任何 LLM 配置来源时跳过生效配置校验，并在通过消息中明确提示“跳过”。必填缺失仍要求抛出带变量名的类型化 `LLMConfigurationError`。
- **追踪跳过语义**：追踪未启用（缺少凭据或显式关闭）时 `tracing_callbacks_and_span` 检查通过并在 `message` 中标注“跳过/降级”，不计入独立 skipped 字段；启用时校验回调与 span 创建。
- **失败诊断**：成功检查的 `message` 为返回文本（`None`/空串归一化为“通过”）；失败检查的 `message` 经脱敏且总长度受限（默认不超过 400 字符），并补充 `duration_ms`（所有结果）、`error_type`、`error_category`（`LLMErrorCategory` 或 `None`）、`retryable`（`LLMError.retryable` 或 `None`）；报告提供 `passed_count`、`failed_count` 与 `failures()` 失败详情列表。
- **模型解析失败**：`run_agent_conformance`/`run()` 不会因模型解析失败直接抛异常，而是让离线检查继续执行，live 检查以原始解析异常的类型/错误类别/可重试标记失败。
- 真实模型调用类检查需要可用网关；确定性检查（策略、脱敏、参数校验、超时、迭代上限、配置卫生）与追踪脱敏离线执行。下游 `wms` 等业务验证命令可保留业务断言并委托 `run_agent_conformance` 执行通用部分。

通用检查执行框架 `maple.llm.verification`（业务自定义断言可复用同一报告模型）：

```python
from maple.llm.verification import CheckSuite, run_check_suite

report = run_check_suite(
    [
        ("wms_business_rule", lambda: "业务断言通过"),
        ("wms_other_rule", check_other_rule),   # 可抛异常；自动隔离为失败结果
    ],
    progress=lambda result: None,               # 每项完成后回调，库模块不打印
)
report.passed, report.passed_count, report.failures()
```

- `CheckSuite` / `run_check_suite` 接收 `Sequence[tuple[name, callable]]` 或 `Mapping[name, callable]`，负责计时、单项异常隔离、结果收集与进度回调；构造时校验检查项形状/名称唯一/可调用性，非法输入统一抛 `LLMValidationError`。
- 检查函数应返回 `str` 或 `None`（`None`/空串视为“通过”），其他返回值作为失败（`LLMValidationError`，不伪装为通过）；返回值的归一化也在单项异常隔离范围内。进度回调异常只记录警告日志（不含原始消息），不中断后续检查。
- `safe_error_message` 对失败消息做脱敏与长度截断；异常字符串化或脱敏失败时回退为异常类型名。
- `CheckResult` 与 `VerificationReport` 分别是现有 `AgentConformanceCheckResult` / `AgentConformanceReport` 的兼容别名，因此业务检查与 `run_agent_conformance` 共用同一套报告模型和失败诊断字段。

完整验收步骤见 `specs/01-agent-llm-capabilities/quickstart.md`。
