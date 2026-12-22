# LLM 与 Agent 开发手册

本手册说明 `src/llm/` 能力包的公开用法、配置项、错误语义、能力边界、已知限制与离线验证方法。实现契约见 `specs/01-agent-llm-capabilities/contracts/llm-capability-contract.md`。

## 1. 能力总览

| 能力 | 公开入口 | 说明 |
| --- | --- | --- |
| 对话 | `chat` / `achat` | 同步/异步单次对话，支持系统提示、历史与用量/结束原因元数据 |
| 流式对话 | `stream_chat` / `astream_chat` | 交付 `TextDeltaEvent` 与 `ChatCompletedEvent` |
| 结构化输出 | `chat_structured` / `achat_structured` | 按调用方 Pydantic 模式校验并返回强类型对象 |
| Agent 编排 | `AgentService.run` / `arun` / `resume` / `aresume` / `stream` / `astream` | 基于 `langchain.agents.create_agent`；多轮会话、结构化输出、工具记录、迭代上限、审批中断-恢复、流式事件 |
| 兼容入口 | `chat_with_tools` | 既有单次无状态 Agent 包装，返回 `ChatResponse` |
| 工具边界 | `ToolRegistry`、`declare_tool`、`ToolDeclaration`、`ToolPolicy` | 副作用声明/策略、超时、错误脱敏、结构化 `ToolResult` 与工具级追踪 |
| 提供方扩展 | `ProviderAdapter`、`ProviderRegistry`、`create_llm`、`get_provider_capabilities`、`run_provider_conformance` | 提供方注册、懒加载、能力声明与一致性检查 |
| 会话存储 | `SessionStore`、`InMemorySessionStore`、`SessionState` | 可替换的会话状态边界与进程内参考实现 |
| 可观测性 | `trace`、`build_callbacks`、`flush_tracing`、`check_tracing_auth` | Langfuse v5 追踪抽象，无凭据自动降级为空操作 |

## 2. 配置项表

配置由环境变量或项目根目录 `.env` 提供（通过 `python-dotenv` 显式加载）。凭据使用 `SecretStr`，不会出现在错误、日志或追踪中。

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
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | Langfuse 追踪凭据 | 否 | — | 任一缺失或 `LANGFUSE_TRACING_ENABLED=false` 时追踪退化为空操作 |
| `LANGFUSE_TRACING_ENABLED` | 追踪开关 | 否 | `true` | 值为 `false`（忽略大小写）时关闭追踪 |

`load_env()`、`load_settings()`、`get_model()`、`get_base_url()`、`get_api_key()`、`require_env()` 为配置辅助函数；不会在模块导入期加载 `.env`。

## 3. 模型调用用法

```python
from llm import (
    ChatMessage, ChatRequest,
    achat, astream_chat, achat_structured, chat, chat_structured, stream_chat,
)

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

## 4. Agent 会话与审批

```python
from llm import AgentService, ApprovalDecision, ChatRequest, InMemorySessionStore

service = AgentService(
    system_prompt="你是电商客服助手",
    tools=[query_order, create_after_sales_request],
    session_store=InMemorySessionStore(),
    response_model=None,             # 可选 Pydantic 模式
    max_iterations=25,
    history_max_messages=50,
    tool_timeout_seconds=10.0,
    tool_policy=None,                # 可选 ToolPolicy
)

result = service.run(ChatRequest(prompt="查询并处理订单 A1003"), session_id="user-1")
if result.status == "awaiting_approval":
    decisions = [
        ApprovalDecision(tool_call_id=item.tool_call_id, decision="approve")
        for item in result.pending_approvals
    ]
    result = service.resume("user-1", decisions)   # 或 await service.aresume(...)
print(result.content)
```

- **唯一 Agent 构造入口**：`AgentService` 内部只调用 `langchain.agents.create_agent`，系统提示通过 `system_prompt` 参数传入。
- **会话**：提供 `session_id` 时，同一会话连续调用保留先前对话与工具结果；不同会话隔离；不提供 `session_id` 时保持单次无状态。每轮结束按 `history_max_messages` 以“消息/工具调用组”为原子块裁剪最旧历史，保留当前轮输入及工具调用与结果配对。
- **响应**：`AgentResponse` 包含 `content`、`status`（`completed`/`awaiting_approval`）、`session_id`、`tool_calls`（工具名、调用标识、参数摘要、状态、结果摘要、错误类别、耗时）、`pending_approvals`、`structured_output`、`finish_reason`、`usage`、`model`、`provider`。`usage` 仅聚合本次运行新生成消息。
- **结构化输出**：构造 `AgentService` 时传入 `response_model=SomeModel`，成功时 `response.structured_output` 为经校验的实例；失败抛 `LLMStructuredOutputError`。
- **迭代上限**：`max_iterations` 映射为 `recursion_limit`；超限抛 `LLMAgentLimitError`，不覆盖既有会话状态，会话可继续用于后续新请求。
- **副作用审批（中断-恢复）**：
  - 未声明副作用的工具默认按潜在副作用处理（`side_effect=True`）；`run`/`arun` 命中需审批工具时在工具执行前暂停，返回 `status="awaiting_approval"` 与 `pending_approvals`（工具名、调用标识、参数摘要）。
  - 调用方通过 `resume(session_id, decisions)` / `aresume(...)` 恢复；审批决定必须与待审批项按 `tool_call_id` 一一对应，批准后同一次调用仅执行一次；拒绝后工具不执行、记录状态为 `rejected` 并由模型继续生成回复。
  - 不提供并行同步审批回调 API；恢复后若再次命中新的副作用工具会再次返回 `awaiting_approval`。
  - 未提供 `session_id` 的副作用工具运行无法暂停恢复，会抛出 `LLMApprovalRequiredError`。
- **并发**：同一 `AgentService` 实例对同一 `session_id` 已有进行中的调用，或会话存在待审批项时再发起新 `run`，抛 `LLMSessionError`。不同会话互不影响。
- **流式**：`service.stream(...)` / `service.astream(...)` 产出 `TextDeltaEvent`、`ToolStartEvent`、`ToolResultEvent`、`ApprovalRequiredEvent`、`AgentCompletedEvent`；审批中断时输出 `ApprovalRequiredEvent` 并结束该次流（不输出完成事件），恢复使用 `resume`/`aresume`。取消时以 `LLMCancelledError` 终止并清理资源。
- **兼容入口**：`chat_with_tools(request, system_prompt, tools=..., llm=..., callbacks=..., max_iterations=...)` 委托 `AgentService` 执行单次无状态运行并返回 `ChatResponse`；若运行停在等待审批，抛 `LLMApprovalRequiredError`。

## 5. 工具安全边界

```python
from llm import ToolPolicy, ToolRegistry, declare_tool

@tool
def my_tool(key: str) -> str:
    """工具描述。"""
    return f"value:{key}"

declare_tool(my_tool, side_effect=False, required_scopes=())  # 只读工具显式声明
registry = ToolRegistry([my_tool], default_timeout_seconds=10.0, policy=ToolPolicy())
result = registry.invoke("my_tool", {"key": "k"}, tool_call_id="c1")
```

- **声明优先级**：`register(tool, declaration=...)` 显式声明 > `declare_tool` 写入的元数据声明 > 默认 `ToolDeclaration()`（`side_effect=True`，按潜在副作用处理）。
- **策略**：`ToolPolicy` 的 `allowed_tools`、`denied_tools` 与 `granted_scopes` 在工具提供给 Agent 前和直接调用前校验；被禁止或授权范围不足的工具不提供给 Agent，直接调用抛 `LLMToolPermissionError`。
- **副作用直接调用保护**：公共 `ToolRegistry.invoke/ainvoke` 不接受审批参数，直接调用 `side_effect=True` 工具始终抛 `LLMToolPermissionError`；副作用工具只能通过 `AgentService` 的中断-恢复审批流程经内部工具中间件执行。中间件要求工具调用名与注册名精确匹配，并为未知工具/策略/审批错误返回结构化错误结果。
- **错误与脱敏**：未知工具抛 `LLMToolNotFoundError`；重复注册抛 `LLMDuplicateToolError`。参数校验失败、超时、执行异常转为 `ToolResult(is_error=True, error_category=...)`，内容为安全模板消息（如 `工具 X 执行失败`/`工具 X 执行超时`），不包含原始异常文本、内部路径或密钥。
- **超时**：同步调用在受限于每注册表 16 个守护线程配额的独立线程中执行并等待；超时后调用方立即收到超时结果，但 Python 无法强杀已启动线程，后台守护线程可能继续运行至结束（并发有界且不阻塞进程退出）。异步 `ainvoke` 使用 `asyncio.wait_for` 可取消协程，取消返回 `LLMCancelledError`。
- **演示工具声明**：`get_weather`、`query_order`、`query_after_sales` 为只读；`create_after_sales_request` 为副作用工具（需审批）。
- **不可信数据**：工具输出仅作为数据回传给模型/调用方，不改变系统提示、工具权限或执行策略。

## 6. 提供方扩展与一致性检查

```python
from llm import (
    ProviderAdapter, ProviderCapabilities, ProviderRegistry,
    create_builtin_provider_registry, get_provider_capabilities,
    run_provider_conformance,
)
```

- 新增提供方步骤：
  1. 实现 `ProviderAdapter` 协议：`capabilities`（`ProviderCapabilities`，包含 `provider_id`、`supported`、`supports_tool_calling`、`supports_structured_output`、`supports_streaming`、`supports_timeout`、`reason`、`alternative`）、`create_model(settings)` 与 `classify_error(exc)`。
  2. 通过 `ProviderRegistry.register(provider_id, loader)` 登记懒加载适配器（适配器模块在 loader 调用时才导入；`ImportError` 转为 `LLMMissingDependencyError`）。
  3. 调用 `run_provider_conformance(provider_id, registry=registry)` 验证注册/能力声明/离线模型构造/异常分类，并在本手册不支持能力表中登记任何未支持项。
- 内置提供方：`openai` 经 `langchain-openai` 接入并声明全部能力（模型构造显式传入 `timeout` 与 `max_retries=0`）；`gemini` 为已知但不受支持项。
- 新增工具来源：实现 `BaseTool`，通过 `declare_tool` 声明或 `ToolRegistry.register(..., declaration=...)` 登记，即自动获得策略、超时、审批、脱敏、结构化结果与工具级追踪能力，无需修改调用方。
- 能力声明要求：`ProviderCapabilities.supports_timeout` 必须对支持显式超时的适配器声明为 `True`（模型创建与能力解析会校验）；适配器 `capabilities` 读取异常或 `classify_error` 失败/返回非 `LLMError` 会被隔离为安全类型化错误，不穿透原始异常。

## 7. 错误语义

运行期公开边界失败均为 `LLMError` 子类，携带 `category` 与 `retryable`（数据契约模型构造校验使用 Pydantic `ValidationError`，符合宪法 X 允许的声明式校验）。错误消息经过脱敏，原始异常仅通过 `__cause__` 保留。

| 错误类 | 类别 | 默认 `retryable` | 场景 |
| --- | --- | --- | --- |
| `LLMConfigurationError` | `configuration` | `False` | 配置缺失/非法、提供方构造配置失败 |
| `LLMMissingDependencyError` | `missing_dependency` | `False` | 提供方适配器缺少运行时依赖 |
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

工具执行失败不抛出异常，而是作为 `ToolResult(is_error=True, error_category=...)` 或错误 `ToolMessage` 返回，保留在 Agent 的工具记录中。

## 8. 能力边界与不支持能力表

| 能力 / 提供方 | 状态 | 原因 / 替代方案 |
| --- | --- | --- |
| `gemini` 提供方 | 已知但不受支持 | 已安装 `langchain-gemini 0.1.1` 为空壳包无模型实现；选择时在模型创建/能力解析阶段快速失败并列出可用提供方 `openai`；使用 `openai`，或在修订宪法依赖约束后单独立项 |
| MCP 协议工具适配 | 不在本次范围 | 工具注册/执行边界与类型化契约保持可扩展，后续独立功能实现 |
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

## 9. 兼容性与迁移

- 既有公开调用方式与符号保留：`ChatMessage`、`ChatRequest`、`ChatResponse`、`ToolResult`、`LLMSettings`、`load_env`、`load_settings`、`get_model`、`get_base_url`、`get_api_key`、`create_llm`、`chat`、`chat_structured`、`chat_with_tools`、`ToolRegistry`、演示工具模型与函数、追踪函数及既有 `llm.__all__` 导出；新增字段均有默认值。
- `AgentService` 使用构造时的 `system_prompt`，`ChatRequest.system_prompt` 在 Agent 会话请求中非空时抛 `LLMValidationError`；传入既有 `ToolRegistry` 时不得同时指定 `tool_policy` 或 `tool_timeout_seconds`（应在注册表配置）。配置 `response_model` 时 `structured_output` 与 `content` 可并存（`content` 通常为空字符串）。无 `session_id` 的副作用工具调用抛 `LLMApprovalRequiredError`，需使用 `session_id` 进入中断-恢复流程。
- 错误类型收敛（宪法 Known Deviation D-1）：原先捕获 `ValueError`/`RuntimeError` 的调用方需迁移为捕获 `LLMError` 对应子类（如 `LLMValidationError`、`LLMConfigurationError`、`LLMAgentLimitError`）；原有校验消息文本保持不变。
- 入口 `maple = "maple:main"` 保持不变；示例流程已改为使用 `AgentService` 并演示副作用审批中断-恢复循环（自动批准演示工具调用）。
- 不修改 `src/rag/` 行为、`pyproject.toml` 依赖与 `uv.lock`。

## 10. 可观测性

- 所有模型调用、结构化输出、流式、Agent 运行/恢复与工具执行均经 `src/llm/tracing.py` 上报 span：`chat`、`chat_structured`、`agent.run`、`agent.resume`、`agent.stream`、`tool_call`。
- 默认（`LLM_TRACE_CONTENT=false`）只记录安全元数据：操作类型、提供方/模型、会话/工具标识、状态、错误类别与 `retryable`、耗时、用量/计数与结果长度；不记录消息正文、工具参数或结果内容。
- 开启 `LLM_TRACE_CONTENT=true` 后记录脱敏内容：屏蔽任意非空已配置的 `LLM_API_KEY`/`LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` 值（含短值）、`scheme://user:password@host` 连接串、敏感 mapping key 与常见 `api_key=...`/`token=...` 键值模式；`AgentResponse` 与 `ApprovalRequest` 的参数/结果摘要同样在截断前脱敏。
- 追踪输出包含 `duration_ms` 与可用时的 `usage`（input/output/total tokens），工具失败记录 `retryable`；未知工具/策略错误与审批校验失败也产生对应 span。
- 未配置 Langfuse 凭据或 `LANGFUSE_TRACING_ENABLED=false` 时追踪退化为空操作；追踪 SDK 初始化/观测/刷新失败会记录标准日志并降级，不改变主流程结果与错误。
- `check_tracing_auth()` 失败抛出脱敏 `LLMTracingError`（保留原因链），示例入口对其降级继续；短生命周期进程退出前调用 `flush_tracing()`（刷新失败降级忽略）。

## 11. 验证命令

```sh
# 单元测试（离线，无需 .env/网络/真实服务）
uv run pytest tests/test_llm_*.py -q
uv run pytest tests/test_rag_*.py -q   # 既有 RAG 基线回归
uv run pytest -q

# 无凭据环境验证
env -u LLM_PROVIDER -u LLM_MODEL -u LLM_BASE_URL -u LLM_API_KEY \
    -u LLM_TIMEOUT_SECONDS -u LLM_MAX_ITERATIONS -u LLM_HISTORY_MAX_MESSAGES \
    -u LLM_TOOL_TIMEOUT_SECONDS -u LLM_TRACE_CONTENT \
    -u LANGFUSE_PUBLIC_KEY -u LANGFUSE_SECRET_KEY -u LANGFUSE_BASE_URL \
    -u RAG_BACKEND -u RAG_EMBEDDING_DIMENSION uv run pytest -q

# 静态检查
uv run pyright
```

完整验收步骤见 `specs/01-agent-llm-capabilities/quickstart.md`。
