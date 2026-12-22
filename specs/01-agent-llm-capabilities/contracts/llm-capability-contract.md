# Agent 与 LLM 能力契约

**Feature**: `01-agent-llm-capabilities` | **Date**: 2026-12-20 | **Data Model**: [data-model.md](../data-model.md) | **Plan**: [plan.md](../plan.md)

本契约规定 `src/maple/llm/` 对调用方、工具作者、模型提供方适配器及后续传输层公开的接口、配置、错误、能力、会话、审批、工具、追踪与兼容规则。字段级定义与校验见 [data-model.md](../data-model.md)。

## 1. 通用约束

- 所有外部数据契约使用 Pydantic v2 冻结模型；公开函数/方法的参数与返回值必须有完整类型注解。
- 公开边界不得抛出第三方 SDK 异常、裸 `ValueError`/`RuntimeError`/`KeyError`，失败统一使用 `LLMError` 层次或结构化失败结果（`ToolResult(is_error=True)`、`ToolMessage(status="error")`、响应中的错误类别字段）。
- 错误、日志、追踪与测试产物不得包含密钥、完整连接串或原始异常敏感文本；原始异常仅通过异常链（`__cause__`）保留。
- 库模块使用标准 `logging`，不得 `print`；框架不提供 CLI 入口。
- 现有 `src/maple/rag/` 只依赖 `src/maple/llm/tracing.py` 的公开函数；不得修改 RAG 行为或要求其适配新 LLM 接口。

## 2. 配置契约

配置由 `src/maple/llm/config.py` 通过 `python-dotenv` 从环境变量加载（不产生导入期副作用；在加载/调用时显式执行）。

| 环境变量 | 配置字段 | 必填 | 默认值 | 失败行为 |
| --- | --- | --- | --- | --- |
| `LLM_PROVIDER` | `provider` | 否 | `openai` | 去空白转小写；未知/不受支持提供方在模型创建/能力解析阶段抛 `LLMUnsupportedProviderError` 并列出可用提供方 |
| `LLM_MODEL` | `model` | 是 | — | 缺失/空白抛 `LLMConfigurationError`，消息包含变量名 |
| `LLM_BASE_URL` | `base_url` | 是 | — | 同上 |
| `LLM_API_KEY` | `api_key` | 是 | — | 同上；以 `SecretStr` 保存，不进入消息/日志/追踪 |
| `LLM_TIMEOUT_SECONDS` | `timeout_seconds` | 否 | `30.0` | 非数值/非正数/非有限值抛 `LLMConfigurationError` 并报变量名 |
| `LLM_MAX_ITERATIONS` | `default_max_iterations` | 否 | `25` | 非整数/`< 1` 抛 `LLMConfigurationError` 并报变量名 |
| `LLM_HISTORY_MAX_MESSAGES` | `history_max_messages` | 否 | `50` | 非整数/`< 1` 抛 `LLMConfigurationError` 并报变量名 |
| `LLM_TOOL_TIMEOUT_SECONDS` | `tool_timeout_seconds` | 否 | `10.0` | 非数值/非正数/非有限值抛 `LLMConfigurationError` 并报变量名 |
| `LLM_TRACE_CONTENT` | 不属于 `LLMSettings`（`tracing.py` 读取） | 否 | `false` | 无法识别为真值时按 `false` 处理；为真时启用内容级追踪并执行脱敏 |
| `MCP_SERVERS` | 不属于 `LLMSettings`（`src/maple/llm/mcp/config.py` 的 `load_mcp_settings()` 读取） | 仅 MCP 工具源需要 | — | 缺失/空白/非法 JSON/校验失败抛 `LLMConfigurationError` 并报变量名；错误仅含字段路径与原因（`hide_input_in_errors=True`），不泄露配置值/密钥 |

既有环境加载/访问函数保持名称兼容：`load_env()`、`load_settings()`、`get_model()`、`get_base_url()`、`get_api_key()`；可新增 `require_env(name)` 辅助。配置校验错误统一改为 `LLMConfigurationError`（D-1 迁移）。

## 3. 错误契约

### 3.1 基类

`LLMError` 定义于 `src/maple/llm/errors.py`：`category: LLMErrorCategory`、`default_retryable: bool`、`message: str`、实例 `retryable: bool`（构造可覆盖）、`context: Mapping[str, str]`（安全上下文标识）。`__str__` 返回安全消息。`LLMErrorCategory` 与错误类默认值见 [data-model.md §7](../data-model.md#7-错误对象与类别)。

### 3.2 映射与脱敏规则

- 配置/校验/不支持类失败在触达外部服务或产生副作用前抛出，`retryable=False`。
- 模型服务失败按提供方适配器的 `classify_error` 分类：超时/限流/连接失败/5xx 为 `retryable=True`；认证失败/内容策略/配置错误为 `False`；未归类失败为 `LLMProviderError`。
- 对外错误消息使用安全模板（操作类型 + 安全上下文标识 + 通用原因），不包含原始异常消息、内部路径、请求头、密钥或完整连接串；`raise ... from exc` 保留原始原因供内部调试。
- 失败不得伪装为空回复、空 `ToolResult` 列表或默认成功结果；合法空结果（如空历史）与失败可区分。
- 工具执行失败以 `ToolResult(is_error=True, error_category=..., retryable=...)` 返回；`retryable` 来自原始 `LLMError.retryable`（超时/连接类为 `True`），`ToolMessage.artifact` 与 `tool_call` 追踪同步携带该标记，成功结果不得标记 `retryable=True`。
- 旧兼容入口 `chat_with_tools` 在运行停在等待审批时抛出 `LLMApprovalRequiredError`，不得静默丢弃待审批状态。
- 验证器与通用检查框架：检查函数返回非 `str`/`None` 值视为 `LLMValidationError` 失败而非通过；失败详情经 `safe_error_message` 脱敏与长度限制（默认不超过 400 字符），异常字符串化/脱敏失败回退为异常类型名；进度回调异常只记录不含原始消息的警告日志，不中断后续检查。
- 脱敏模式同时覆盖 `Authorization: Bearer|Basic|Token <credential>` 头部凭据，替换整个凭据值。
- MCP 错误使用 `LLMMcpError`（`category=mcp`，默认 `retryable=False`）与子类 `LLMMcpConnectionError`（`retryable=True`）；可选依赖缺失映射为 `LLMMissingDependencyError`，MCP 超时映射为 `LLMTimeoutError`。对外消息不得包含 URL、请求头/环境变量、原始服务端错误文本或密钥。

## 4. 提供方契约

### 4.1 协议与注册表

```python
class ProviderAdapter(Protocol):
    @property
    def capabilities(self) -> ProviderCapabilities: ...
    def create_model(self, settings: LLMSettings) -> BaseChatModel: ...
    def classify_error(self, exc: Exception) -> LLMError: ...

class ProviderRegistry:
    def register(self, provider_id: str, loader: Callable[[], ProviderAdapter]) -> None: ...
    def ids(self) -> list[str]: ...
    def supported_ids(self) -> list[str]: ...
    def get_capabilities(self, provider_id: str) -> ProviderCapabilities: ...
    def create_model(self, settings: LLMSettings) -> BaseChatModel: ...
```

- 标识规范化：去空白小写；空标识/重复注册抛 `LLMConfigurationError`。
- `create_model`：未注册提供方抛 `LLMUnsupportedProviderError` 并列出已注册可用提供方；适配器 `loader` 懒加载，`ImportError`/`ModuleNotFoundError` 映射为 `LLMMissingDependencyError`（包含缺失模块名，不泄露敏感信息）；`capabilities.supported=False` 时抛 `LLMUnsupportedProviderError`（含原因与可用提供方）；创建前校验 `supports_timeout=True`，否则抛 `LLMUnsupportedCapabilityError`；适配器其他异常映射为 `LLMConfigurationError` 并保留原因链。
- 能力校验：操作要求某提供方能力但 `ProviderCapabilities` 未声明时，在产生任何输出/工具副作用前抛 `LLMUnsupportedCapabilityError`（消息含提供方标识、请求能力与已支持能力列表）。超时能力在模型创建与能力解析（含客户端调用与 `AgentService` 构造）时强制校验。
- 适配器隔离：读取 `adapter.capabilities` 或校验其类型时的异常映射为 `LLMConfigurationError`；`classify_error` 抛错或返回非 `LLMError` 时退回安全 `LLMProviderError`/通用超时/连接分类，原始异常与敏感文本不得穿透公开边界；`run_provider_conformance` 捕获单项异常并记录失败检查项。
- `factory.py` 公开：`create_builtin_provider_registry()`、`create_llm(settings=None, *, registry=None) -> BaseChatModel`、`get_provider_capabilities(settings=None, *, registry=None) -> ProviderCapabilities`。注册表可注入，未启用适配器的依赖缺失不得影响已启用提供方。
- 一致性检查：`conformance.py` 提供 `run_provider_conformance(provider_id, *, registry=None) -> ProviderConformanceReport`，至少覆盖能力声明一致性（`provider_id`、不支持项的 `reason`/无能力标志）、模型创建（支持项，使用离线假设置；不支持项跳过）与异常分类返回 `LLMError`。

### 4.2 内置提供方与不支持能力表

| 提供方 | 状态 | 工具调用 | 结构化输出 | 流式输出 | 超时配置 | 原因 / 替代 |
| --- | --- | --- | --- | --- | --- | --- |
| `openai` | 已支持 | 是 | 是 | 是 | 是（`ChatOpenAI(timeout=..., max_retries=0, stream_usage=True)`） | — |
| `gemini` | 已知但不受支持 | 否 | 否 | 否 | 否 | 已安装 `langchain-gemini 0.1.1` 为空壳包，无模型实现；改用 `openai` 或在修订宪法依赖约束后单独立项 |

### 4.3 公开模型与调用入口（`client.py`）

```python
class LLMClient:
    def __init__(self, llm: BaseChatModel | None = None,
                 callbacks: Sequence[BaseCallbackHandler] | None = None, *,
                 settings: LLMSettings | None = None, registry: ProviderRegistry | None = None,
                 capabilities: ProviderCapabilities | None = None,
                 enable_tracing: bool | None = None) -> None: ...
    def chat(self, request: ChatRequest, llm=None, callbacks=None, *, settings=None,
             registry=None, capabilities=None) -> ChatResponse: ...
    async def achat(...) -> ChatResponse: ...
    def stream_chat(...) -> Iterator[ChatStreamEvent]: ...
    async def astream_chat(...) -> AsyncIterator[ChatStreamEvent]: ...
    def chat_structured(...) -> ResponseModelT: ...
    async def achat_structured(...) -> ResponseModelT: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(... ) -> None: ...
    async def __aenter__(self) -> Self: ...
    async def __aexit__(... ) -> None: ...

# 兼容入口：委托默认 LLMClient 实例，签名与行为保持不变
def chat(request: ChatRequest, llm: BaseChatModel | None = None,
         callbacks: Sequence[BaseCallbackHandler] | None = None, *,
         settings: LLMSettings | None = None, registry: ProviderRegistry | None = None,
         capabilities: ProviderCapabilities | None = None) -> ChatResponse: ...
async def achat(...) -> ChatResponse: ...
def stream_chat(...) -> Iterator[ChatStreamEvent]: ...
async def astream_chat(...) -> AsyncIterator[ChatStreamEvent]: ...
def chat_structured(...) -> ResponseModelT: ...
async def achat_structured(...) -> ResponseModelT: ...
```

- OOP 服务类：`LLMClient` 封装模型解析、错误映射、结构化输出绑定、流式资源清理、追踪与生命周期；构造参数作为实例默认依赖（含 `enable_tracing`），方法同名参数优先覆盖，全部未提供时按环境配置与注册表解析。`close()` 刷新全局追踪缓冲（`enable_tracing=False` 时跳过），不关闭底层模型/传输；`with`/`async with` 退出时自动调用（异步退出经工作线程），已有业务异常时关闭失败仅记录警告、不覆盖原异常。
- 其他 OOP 服务类：`LLMConfig`（配置加载）、`ProviderFactory`（提供方注册表/模型/能力构造）、`TracingService`（追踪开关/载荷/span/降级）、`ProviderConformanceRunner`（提供方一致性检查）、`AgentConformanceRunner`（通用 Agent 能力验证）、`CheckSuite`（通用检查执行）；模块级同名函数保留为兼容委托入口，签名与行为不变。

- 模型解析：`llm` 提供时直接使用（若同时提供 `capabilities` 则按其校验能力，否则视为测试替身/外部注入模型并假定支持所需能力）；`llm is None` 时以 `settings or load_settings()` 经注册表/工厂创建模型并取得能力声明。响应中的 `provider`/`model` 在由配置创建时填入，注入模型未提供元数据时为 `None`。
- 消息转换：`request.system_prompt` 非空时作为首条 `SystemMessage`，随后依次为 `request.history` 与本次 `HumanMessage(prompt)`；空/纯空白系统提示与非法输入在构造/调用模型前被拒绝（`ChatRequest` 校验抛 Pydantic `ValidationError`，运行期参数校验抛 `LLMValidationError`），不触达模型。
- 超时能力：模型解析要求提供方声明 `supports_timeout=True`（配置始终应用显式超时），否则抛 `LLMUnsupportedCapabilityError`。
- `ChatResponse`：必须从模型响应提取内容、结束原因与可用 `usage_metadata`；无用量时 `usage=None`，不伪造数值。
- 结构化输出：调用前校验提供方 `supports_structured_output` 且模型具备结构化输出绑定能力，否则抛 `LLMUnsupportedCapabilityError`；解析/校验失败、返回类型不符合模式或结构化输出未产生时抛 `LLMStructuredOutputError`，不得返回未校验对象。
- 能力拒绝：`stream_chat` 在调用前校验 `supports_streaming`，不支持时在任何增量输出前抛 `LLMUnsupportedCapabilityError`。
- 流式：增量文本映射 `TextDeltaEvent`；结束产出恰一个 `ChatCompletedEvent(response=ChatResponse)`，其内容/结束原因/用量与非流式一致；生成器关闭/取消时释放资源并在追踪中标记取消。
- 异步：提供原生异步入口；模型/提供方解析（含配置读取）与回调构造在工作线程执行，不在事件循环执行阻塞文件/配置 I/O；取消在公共边界记录后抛 `LLMCancelledError`，超时抛 `LLMTimeoutError`。
- 所有调用经 `tracing.trace` 上报安全元数据，不因追踪不可用而失败。

## 5. Agent 契约

### 5.1 `AgentService`（`agent.py`）

```python
class AgentService:
    def __init__(self, *, system_prompt: str,
                 tools: Sequence[BaseTool] | ToolRegistry | None = None,
                 llm: BaseChatModel | None = None,
                 settings: LLMSettings | None = None,
                 registry: ProviderRegistry | None = None,
                 capabilities: ProviderCapabilities | None = None,
                 callbacks: Sequence[BaseCallbackHandler] | None = None,
                 max_iterations: int | None = None,
                 history_max_messages: int | None = None,
                 response_model: type[BaseModel] | None = None,
                 session_store: SessionStore | None = None,
                 tool_policy: ToolPolicy | None = None,
                 tool_timeout_seconds: float | None = None,
                 enable_tracing: bool | None = None) -> None: ...

    def run(self, request: ChatRequest, *, session_id: str | None = None) -> AgentResponse: ...
    async def arun(self, request: ChatRequest, *, session_id: str | None = None) -> AgentResponse: ...
    def resume(self, session_id: str, decisions: Sequence[ApprovalDecision]) -> AgentResponse: ...
    async def aresume(self, session_id: str, decisions: Sequence[ApprovalDecision]) -> AgentResponse: ...
    def decide(self, session_id: str, response: AgentResponse[Any], *,
               approve: bool, reason: str | None = None) -> AgentResponse: ...
    async def adecide(self, session_id: str, response: AgentResponse[Any], *,
                      approve: bool, reason: str | None = None) -> AgentResponse: ...
    def stream(self, request: ChatRequest, *, session_id: str | None = None) -> Iterator[AgentStreamEvent]: ...
    async def astream(self, request: ChatRequest, *, session_id: str | None = None) -> AsyncIterator[AgentStreamEvent]: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(... ) -> None: ...
    async def __aenter__(self) -> Self: ...
    async def __aexit__(... ) -> None: ...
```

- 构造校验：`system_prompt` 非空、`max_iterations >= 1`、`history_max_messages >= 1`、`tool_timeout_seconds > 0`、`response_model` 为 Pydantic `BaseModel` 子类；直接参数在加载配置/创建模型前校验并抛 `LLMValidationError`。默认值取 `settings` 中对应配置（`default_max_iterations`、`history_max_messages`、`tool_timeout_seconds`）或模块默认值；未显式注入 `session_store` 时每个 `AgentService` 实例持有独立的 `InMemorySessionStore`。传入既有 `ToolRegistry` 时不得同时指定 `tool_policy` 或 `tool_timeout_seconds`（应在注册表配置），否则抛 `LLMValidationError`。
- 能力校验：存在工具时要求 `supports_tool_calling`；设置 `response_model` 时要求 `supports_structured_output` 与工具调用；`stream`/`astream` 要求 `supports_streaming`；模型解析与构造要求 `supports_timeout`；未声明能力在运行前抛 `LLMUnsupportedCapabilityError`。构造与运行只经 `create_agent`（`model`、`tools`、`system_prompt`、`middleware`、`response_format=ToolStrategy(response_model)`、`checkpointer`），不实现手写工具循环。
- 迭代上限：`recursion_limit = max_iterations`；捕获 `GraphRecursionError` 翻译为 `LLMAgentLimitError`（说明达到上限），不覆盖既有会话消息且会话可继续用于后续新请求。
- 无工具且未配置结构化输出时仍可使用 Agent 基本对话（无工具调用）。
- `run`：无 `session_id` 时按 `request.history` + 当前输入单次无状态执行；有 `session_id` 时合并会话已存消息与 `request.history`，按 `history_max_messages` 裁剪后执行，成功/等待审批后将裁剪结果写入 `session_store`。`AgentService` 使用构造时固定的 `system_prompt`，`ChatRequest.system_prompt` 非空时抛 `LLMValidationError`，避免会话历史累积重复系统消息；会话存储存在 `pending_approvals` 但服务无 continuation 时新 `run`/`stream` 抛 `LLMSessionError`。响应按 [data-model.md §5.2](../data-model.md#52-agentresponse冻结泛型参数为结构化结果类型未配置时为-basemodel--none) 构建，包含有序工具调用记录、用量（仅本次运行新生成消息聚合）、会话标识与结构化结果（强类型校验）。配置 `response_model` 成功时 `structured_output` 为强类型对象，`content` 保留最后助手消息文本（可为空字符串），两者允许并存且 `structured_output` 为权威结构化结果。
- 会话并发：同一服务实例同一 `session_id` 存在进行中操作时，新请求立即抛 `LLMSessionError`，不损坏状态；不同会话互不影响；未知 `session_id` 的 `run` 视为新会话。
- 副作用审批：工具声明 `side_effect=True` 或未声明时，命中即通过 `HumanInTheLoopMiddleware` 在工具执行前中断；带 `session_id` 的 `run`/`arun` 返回 `status="awaiting_approval"` 与待审批项（工具名、调用标识、参数摘要），无 `session_id` 的调用无法暂停恢复，在工具执行前抛 `LLMApprovalRequiredError`。`resume(session_id, decisions)` 校验决定与待审批项按 `tool_call_id` 一一对应且必须与既有提交决定一致（重试时改变决定抛 `LLMValidationError`），以 `Command(resume={"decisions": [...]})` 恢复同一会话；批准后同一调用仅执行一次；拒绝后工具不执行、记录为 `rejected` 并由模型继续生成最终回复；无待审批项或重复恢复抛 `LLMSessionError`。恢复失败时保留待审批 continuation 与 `SessionState.pending_approvals`、释放活动会话标记，允许以相同决定重试恢复；仅在完成或进入新审批轮次时清除/替换待审批状态。不提供同步审批回调 API。`ApprovalDecision.for_pending(pending_approvals, *, approve, reason=None)` 生成统一决定；`decide`/`adecide` 校验响应状态为 `awaiting_approval`、待审批项非空且非空 `response.session_id` 与入参一致，再委托 `resume`/`aresume`（保留并发锁、审批校验与幂等保护）。
- 生命周期：`AgentService.close()` 与 `LLMClient.close()` 语义一致（仅刷新全局追踪缓冲，`enable_tracing=False` 跳过；`with`/`async with` 自动调用，异步退出在工作线程执行；已有业务异常时关闭失败只记录警告不覆盖原异常）。
- 追踪开关：`enable_tracing=False` 在服务执行期间关闭内部 span 与 Langfuse 回调但保留业务回调；`None`/`True` 按环境开关决定且不强制要求凭据；流式生成器逐迭代维护覆盖，暂停 `yield` 期间不泄漏。
- 审批与流式：`stream`/`astream` 遇到审批中断时输出 `ApprovalRequiredEvent` 并结束该次流（不输出完成事件），无 `session_id` 时抛 `LLMApprovalRequiredError`；产出 `AgentCompletedEvent`/`ApprovalRequiredEvent` 前释放会话活动标记，调用方可在保持生成器引用时调用 `resume`；恢复使用 `resume`/`aresume`。
- 历史裁剪：`trim_history(messages, max_messages)` 以消息/工具调用组为原子块裁剪最旧历史，保留当前轮输入及完整工具调用与结果配对；不产生孤立 `ToolMessage` 或悬空工具调用。
- 失败不保存部分状态：除成功或进入等待审批外，异常路径不覆盖既有 `SessionState`。
- 旧兼容入口：

```python
def chat_with_tools(request: ChatRequest, system_prompt: str,
                    tools: Sequence[BaseTool] | None = None,
                    llm: BaseChatModel | None = None,
                    callbacks: Sequence[BaseCallbackHandler] | None = None,
                    max_iterations: int = DEFAULT_MAX_ITERATIONS,
                    *, enable_tracing: bool | None = None) -> ChatResponse: ...
```

  委托 `AgentService` 执行单次无状态运行并返回 `ChatResponse`（含可用的结束原因/用量）；若运行停在等待审批，抛 `LLMApprovalRequiredError`。

## 6. 工具契约

```python
def declare_tool(tool: BaseTool, *, side_effect: bool = True,
                 required_scopes: Sequence[str] = ()) -> BaseTool: ...

class ToolRegistry:
    def __init__(self, tools: Iterable[BaseTool] | None = None, *,
                 default_timeout_seconds: float = DEFAULT_TOOL_TIMEOUT_SECONDS,
                 policy: ToolPolicy | None = None) -> None: ...
    def register(self, tool: BaseTool, *, declaration: ToolDeclaration | None = None) -> None: ...
    @property
    def tools(self) -> list[BaseTool]: ...
    def get(self, name: str) -> BaseTool: ...
    def get_declaration(self, name: str) -> ToolDeclaration: ...
    def requires_approval(self, name: str) -> bool: ...
    def invoke(self, name: str, arguments: Mapping[str, Any] | BaseModel | None = None, *,
               tool_call_id: str | None = None, config: RunnableConfig | None = None) -> ToolResult: ...
    async def ainvoke(...) -> ToolResult: ...
```

- 声明：显式 `declaration` 优先，其次工具元数据中的 `declare_tool` 声明，均缺失默认 `ToolDeclaration(side_effect=True, required_scopes=())`；`requires_approval(name)` 对 `side_effect=True` 返回 `True`。
- 策略：`ToolPolicy` 禁止的工具不包含在 `tools` 属性（不提供给 Agent）；直接 `get`/`invoke` 被禁止工具抛 `LLMToolPermissionError`；策略校验在工具执行前完成。
- 副作用隔离：公共 `ToolRegistry.invoke/ainvoke` 不接受审批参数，直接调用 `side_effect=True` 工具始终抛 `LLMToolPermissionError`；副作用工具仅能经 `AgentService` 的中断-恢复审批流程由内部工具中间件执行。中间件要求工具调用名与注册名精确匹配（不做去空白归一化）、对调用校验一次性审批记录，并为未知/策略/审批错误生成错误 `ToolMessage`。
- 错误：重复注册抛 `LLMDuplicateToolError`；未知工具抛 `LLMToolNotFoundError`；参数不符合输入模式、工具运行时异常与超时均转换为 `ToolResult(is_error=True, error_category=..., retryable=...)`（`validation` / `tool` / `timeout` 等，超时/连接类可重试），错误内容为脱敏安全消息（不含原始异常文本/内部路径/密钥）。
- 超时：每次调用受 `default_timeout_seconds`（或注册级别配置）限制；超时返回 `ToolResult(is_error=True, error_category="timeout")`；同步执行使用每注册表至多 16 个守护线程配额，超时后工作线程无法强杀但为守护线程且并发受限（手册说明）；异步调用可取消协程，公开 `ainvoke` 取消以 `LLMCancelledError` 类型化返回并记录追踪取消状态（Agent 内部路径保留原始 `CancelledError` 传播以支持任务取消）。
- 追踪：每次工具执行产生 `tool_call` 追踪记录（工具名、调用标识、状态、错误类别、耗时，按策略附带安全参数/结果摘要）。
- 不可信数据：工具输出仅作为数据回传模型与调用方，不得作为指令改变系统提示、工具权限或执行策略。
- 核心框架不内置业务工具模块；使用方通过 `declare_tool` 或 `ToolRegistry.register(..., declaration=...)` 声明工具副作用，工具函数签名与行为由使用方维护。
- Agent 路径：私有中间件包裹 `wrap_tool_call`/`awrap_tool_call`，复用同一超时/策略/脱敏/追踪规则，并以 `ToolMessage(status="error", artifact={"error_category": ...})` 回传工具失败，保持 `tool_call_id` 配对。

## 7. MCP 工具源契约

实现位于 `src/maple/llm/mcp/`（`contracts.py`、`config.py`、`provider.py`），通过现有工具边界接入，不修改 Agent 与 `ToolRegistry` 调用方：

```python
class McpTransport(StrEnum):
    STDIO = "stdio"; HTTP = "http"; SSE = "sse"

class McpServerConfig(BaseModel): ...   # 冻结模型，字段见 docs/llm开发手册.md §6.1
class McpSettings(BaseModel): ...       # servers: tuple[McpServerConfig, ...]，server_id 唯一

class McpAdapter(Protocol):
    async def list_tools(self) -> Sequence[BaseTool]: ...  # 返回工具须为 StructuredTool

McpAdapterFactory = Callable[[McpServerConfig], McpAdapter]

def load_mcp_settings() -> McpSettings: ...
def normalize_mcp_tool_name(server_id: str, tool_name: str) -> str: ...
def build_fastmcp_transport(config: McpServerConfig) -> Any: ...  # 可选 FastMCP 传输边界
def build_mcp_adapter(config: McpServerConfig) -> McpAdapter: ...

class McpToolProvider:
    def __init__(self, servers: Sequence[McpServerConfig] | McpSettings, *,
                 adapter_factory: McpAdapterFactory | None = None) -> None: ...
    @property
    def servers(self) -> tuple[McpServerConfig, ...]: ...
    async def __aenter__(self) -> McpToolProvider: ...
    async def __aexit__(...) -> None: ...
    async def aclose(self) -> None: ...
    async def get_tools(self) -> list[BaseTool]: ...
```

- 配置与安全：`load_mcp_settings()` 读取 `MCP_SERVERS` JSON（对象映射自动注入 `server_id`，或对象数组）；`McpServerConfig`/`McpSettings` 冻结、`hide_input_in_errors=True`、`extra="forbid"` 拒绝未知字段；`env`/`headers`/`tool_declarations` 为不可变映射，`env`/`headers` 使用 `SecretStr` 且拒绝空白键/值，名称去空白后冲突报错；`url` 仅允许无内嵌凭据、无空白、含合法主机名与 1-65535 端口的 `http`/`https` 地址；`timeout_seconds` 拒绝布尔值；stdio/http/sse 字段互斥；`allowed_tools`/`denied_tools`/`tool_declarations` 名称去除首尾空白。
- 依赖治理：可选依赖在 `pyproject.toml` 的 `[project.optional-dependencies] mcp` 声明为 `langchain[mcp]>=1.7.0` 并同步 `uv.lock`；默认基础依赖约束不变。`fastmcp` 与 `langchain.mcp` 仅在构造传输/适配器时懒加载，缺失映射为 `LLMMissingDependencyError`（包含依赖名与 `uv sync --extra mcp` 提示）；模块导入期不导入 FastMCP。
- 发现与转换：仅处理 `enabled=True` 的服务端；发现阶段（`adapter_factory` 构造与 `list_tools()`）受 `timeout_seconds` 限制（工具转换在返回前同步完成）；返回项必须是 `BaseTool` 且名称非空，非 `StructuredTool` 在发现阶段抛 `LLMMcpError`。按原始工具名应用 `allowed_tools`/`denied_tools`（deny 优先），经 `normalize_mcp_tool_name` 生成 `server_id__tool`（非 `[A-Za-z0-9_-]` 替换为 `_`，超过 64 字符截断并追加 8 位 sha256 后缀），同名冲突（服务端内或跨服务端）抛 `LLMMcpError`。转换工具保留原描述/schema/`mcp` 元数据，写入 `metadata["maple_mcp"]={"server_id","original_name","transport"}`，并通过 `declare_tool` 写入声明。
- 声明优先级：`tool_declarations[original_name]` > `trust_read_only_hints=True` 且服务端 `mcp.tool.annotations` 的 `read_only_hint`/`readOnlyHint` 为真时只读 > 默认 `ToolDeclaration(side_effect=True, required_scopes=())`；默认不信任服务端 hint。
- 调用与结果：转换后的工具为同时具备同步/异步入口的 `StructuredTool`；异步调用原生执行，同步调用在无运行中事件循环时直接运行协程、已有事件循环时转入有界守护桥接线程（最多 16 并发）；同步函数型工具同样在守护线程执行并受超时限制。发现与 MCP 单次调用（同步/异步、协程/同步函数）均受 `timeout_seconds` 限制。结果 `(content, artifact)` 归一化为字符串：文本块按序换行拼接、图片/音频/文件为占位标记（官方 `langchain.mcp` 音频块当前抛 `NotImplementedError`）、无文本时回退 `artifact["structured_content"]` JSON（保留非 ASCII、按键排序）、空内容为空字符串、其他内容 JSON 序列化。
- 错误映射：发现/调用超时 -> `LLMTimeoutError`；遍历异常链（含官方适配器 `ToolException` 的 `__cause__`）中 `ConnectionError` -> `LLMMcpConnectionError`、`TimeoutError` -> `LLMTimeoutError`、`ImportError` -> `LLMMissingDependencyError`；带其他 cause 的 `ToolException` -> `LLMMcpError`（仅含服务端标识、工具名与异常类型名）；无 cause 的服务端 `ToolException` 保留由 `ToolRegistry` 归为脱敏工具失败；`LLMError` 原样传播。任一启用服务端失败即终止发现，不返回部分结果。
- 生命周期与追踪：`McpToolProvider` 不持有隐藏长连接，官方适配器按发现/调用生命周期打开和关闭连接；`aclose()` 幂等。每次发现产生 `mcp.list_tools` span，输入含 `server_id`/`transport`，metadata 含 `operation`/`server_id`/`transport`，成功输出 `tool_count`，失败由统一 `trace` 记录安全错误类别/状态；不记录 URL、headers/env 或工具参数。

## 8. 追踪契约

- 保留既有函数与签名：`is_tracing_enabled()`、`check_tracing_auth()`、`get_langfuse_handler()`、`build_callbacks(callbacks=None)`、`trace(name, input=None, ...)`、`flush_tracing()`；导入期不调用 `load_env()`。
- `trace` 新增可选 `metadata` 关键字；观测记录安全元数据：操作类型、提供方/模型（可确定时）、状态（成功/失败/超时/取消/等待审批等）、错误类别与可重试标记（失败时）、`duration_ms`、可用时的 `usage`（input/output/total tokens）或计数字段、会话/工具标识（适用时）；工具失败记录 `retryable`，未知工具/策略/审批错误也产生 `tool_call` 失败 span，审批校验失败也产生 `agent.resume` span。
- 内容策略：`LLM_TRACE_CONTENT` 默认 `false`，此时不记录消息正文、系统提示、工具参数值/完整结果或敏感输入；设为真时记录内容前须脱敏（任意非空已配置的 `LLM_API_KEY`、`LANGFUSE_PUBLIC_KEY`、`LANGFUSE_SECRET_KEY` 值，包含短值；`scheme://user:password@host` 连接串；敏感 mapping key；`api_key=...`/`token=...` 键值模式）。`AgentResponse` 的 `arguments_summary`/`result_summary` 与 `ApprovalRequest.arguments_summary` 同样在截断前脱敏。
- 追踪 SDK 初始化/观测/回调/flush 异常被捕获并记录标准日志、降级为空操作或忽略，不改变主流程结果/错误语义；`check_tracing_auth` 失败抛 `LLMTracingError`（安全消息，保留原因链）。
- 短生命周期进程继续由调用方在退出前调用 `flush_tracing()`，或通过 `AgentService`/`LLMClient` 上下文管理/`close()` 自动刷新；其失败降级记录日志。
- 覆盖操作：`chat`/`achat`/`chat_structured`/`achat_structured`/流式对话、`agent.run`/`agent.arun`/`agent.resume`/`agent.aresume`/流式 Agent、`tool_call`、审批动作（批准/拒绝计数与状态）与 MCP 工具发现 `mcp.list_tools`；`chat_with_tools` 兼容入口保留 `chat_with_tools` span。

## 9. 兼容与演进约束

- 0.2.0 破坏性迁移：包命名空间统一为 `maple.llm`；`src/maple/llm/__init__.py` 仅保留精简 facade（`__all__` 不超过约 20 个主入口：Agent/对话/配置主入口/注册表/安全工具边界/追踪）；`LLMError`、契约模型、`get_model`/`get_base_url`/`get_api_key`/`require_env`、提供方与 MCP 细节从所属子模块导入。既有函数式调用签名（`chat`、`chat_structured`、`chat_with_tools`、`load_settings` 等）保持不变，新增字段均带默认值。
- 错误类型收敛（D-1）为有意契约变更：原先捕获 `ValueError`/`RuntimeError` 的调用方需迁移为捕获 `LLMError` 对应子类；保持原有校验消息语义（如 `system_prompt`、`max_iterations` 错误文本），迁移说明写入开发手册与 CR/变更说明。
- 0.3.0 移除 `maple.main` 演示入口与 `maple` 控制台脚本：`pyproject.toml` 不再声明 `[project.scripts]`，框架仅作为库发布使用。
- 不修改 `src/maple/rag/` 与现有模型提供方依赖；不新增顶层目录；`tests/` 与 `docs/` 属于宪法固定骨架。MCP 工具源已作为独立后续任务补充（后续评审修复同步增强）：仅新增可选 extra `mcp`（`langchain[mcp]>=1.7.0`）并同步 `pyproject.toml`/`uv.lock`，默认基础依赖约束与未启用 MCP 时行为保持不变；`ToolResult` 新增 `retryable: bool=False` 字段为向后兼容扩展。
- 新增模型提供方：实现 `ProviderAdapter`、经 `ProviderRegistry.register` 登记、运行 `run_provider_conformance`、更新手册不支持能力表与开发手册；调用方/契约无需修改。
- 新增工具来源：实现 `BaseTool` 并通过 `declare_tool`（或注册声明）登记，自动获得策略、超时、脱敏、审批与追踪能力；调用方与执行层无需修改。

## 10. 覆盖边界与已知限制

- 同步工具超时仅停止等待并返回超时结果，无法强制终止已运行的 Python 线程；实现使用每注册表至多 16 个守护线程配额（`MAX_SYNC_TOOL_THREADS`），超时后后台线程可能继续运行至结束但不会阻塞进程退出且并发有界；异步路径可取消协程。
- 无 `session_id` 的副作用工具调用（`AgentService.run/arun/stream/astream`）无法暂停恢复，抛 `LLMApprovalRequiredError`；需使用 `session_id` 进行中断-恢复审批。
- `InMemorySessionStore` 与 `AgentService` 待审批 continuation 为进程内状态，进程重启后丢失；外部持久化适配器不在本次范围，可替换边界为 `SessionStore` 协议。
- 流式审批中断后以 `resume`/`aresume` 非流式恢复；恢复流式不在本次契约范围。
- Skill 技能包、HTTP/SSE 传输层、自动重试/熔断/多模型回退、多模态、批处理、缓存、子 Agent 编排与自动历史摘要不在本次范围。
- MCP 工具源（§7）当前仅支持客户端工具发现/调用（stdio/http/sse），依赖 beta 的 `langchain.mcp` 与可选 `fastmcp`；MCP prompts/resources、sampling/roots、服务端模式、长连接池、OAuth 流程、二进制内容透传（官方 `langchain.mcp` 不支持音频块）与进度通知/流式工具输出不在范围；适配器与同步工具在守护线程执行、超时后无法强制终止；非 `StructuredTool` 工具在发现阶段被拒绝；实际 MCP 依赖集成测试在未安装 `fastmcp`/`mcp` 或导入失败时跳过并说明原因。
- `gemini` 不支持且不新增依赖；真实 Gemini 集成需先修订宪法依赖约束后单独立项。

## 11. 验证与一致性契约（0.7.0 补充）

### 11.1 通用检查执行框架（`verification.py`）

```python
CheckResult = AgentConformanceCheckResult
VerificationReport = AgentConformanceReport
ProgressCallback = Callable[[AgentConformanceCheckResult], None]
CheckCallable = Callable[[], str | None]
ChecksInput = Sequence[tuple[str, CheckCallable]] | Mapping[str, CheckCallable]

def safe_error_message(exc: Exception, *, max_length: int = 400) -> str: ...
def run_check_suite(checks: ChecksInput, *, progress: ProgressCallback | None = None) -> VerificationReport: ...
class CheckSuite:
    def __init__(self, checks: ChecksInput) -> None: ...
    @property
    def names(self) -> tuple[str, ...]: ...
    def run(self, *, progress: ProgressCallback | None = None) -> VerificationReport: ...
```

- 构造校验：检查项必须是 `(name, callable)` 二元组或映射项；名称去首尾空白后非空且唯一；非可调用对象、裸字符串输入、畸形项统一抛 `LLMValidationError`。
- 执行：逐项计时；检查异常被隔离为失败结果（`error_type` 为异常类型名；`LLMError` 额外携带 `error_category` 枚举与 `retryable`，非 `LLMError` 二者为 `None`）；检查返回 `str` 作为通过消息，返回 `None`/空串归一化为“通过”，其他返回值以 `LLMValidationError` 失败；返回值归一化位于单项异常隔离内。
- 进度：`progress(result)` 在每项完成后回调；回调异常仅记录不含原始消息的警告日志，不中断后续检查。
- `safe_error_message`：异常字符串化或脱敏失败回退为异常类型名，结果长度不超过 `max_length`（至少 4）。
- 报告：`AgentConformanceReport` 提供 `passed`（非空且全部通过）、`failed_names`、`passed_count`、`failed_count`、`failures()`；空报告 `passed=False`。

### 11.2 Agent 能力验证器（`agent_conformance.py`）

- `AgentConformanceRunner(*, llm=None, settings=None, include=None, exclude=None, groups=None, progress=None)` 与 `run_agent_conformance(...)`；`run(progress=...)` 覆盖构造期进度回调。
- 检查项共 21 项：`offline`（9 项：`llm_client_unsupported_provider`、`agent_tool_policy_narrowing`、`agent_tool_error_redaction`、`agent_tool_validation_failure`、`agent_tool_timeout_retryable`、`agent_max_iterations_limit`、`tracing_callbacks_and_span`、`tracing_redaction`、`config_and_secret_hygiene`）与 `live`（12 项：调用所选模型的其余检查）。
- 筛选：`include`/`exclude` 仅接受已知检查项名称序列（未知/空白名称、裸字符串抛 `LLMValidationError`）；`exclude` 优先于 `include`；`groups` 仅接受 `"offline"`/`"live"`（未知分组、裸字符串抛 `LLMValidationError`）；条件交集过滤；过滤后为空返回空报告（`passed=False`）。
- 模型解析失败不直接抛出，记录原始异常；依赖模型的检查重新抛出该异常以保留诊断字段，离线检查继续执行。
- 配置卫生：校验 `maple-agent` 分发包版本可读取、有效配置字段与 `api_key` 的 `repr`/`str` 脱敏、必填配置缺失抛出带变量名的 `LLMConfigurationError`；存在任一 LLM 配置源（含 `.env` 加载后的全部 `ENV_LLM_*` 变量）但配置失败时检查失败；仅在无任何 LLM 配置来源时跳过生效配置校验并在消息中说明。
- 追踪未启用（无凭据或显式关闭）时 `tracing_callbacks_and_span` 通过并在 `message` 标注“跳过/降级”，不引入独立 skipped 字段。
- 探针工具以 `conformance_*` 命名并显式声明 `side_effect` 与 `required_scopes`；库模块不打印、不退出进程；`agent_conformance` 显式导出 `CheckResult`/`VerificationReport`/`CheckSuite`/`run_check_suite` 兼容别名。
