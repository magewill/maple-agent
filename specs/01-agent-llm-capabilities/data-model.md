# Data Model: Agent 与 LLM 能力补齐与完善

**Feature**: `01-agent-llm-capabilities` | **Date**: 2026-12-20 | **Plan**: [plan.md](./plan.md) | **Contract**: [llm-capability-contract.md](./contracts/llm-capability-contract.md)

本文件定义全部公开数据契约、内部会话状态与状态迁移。除特别标注“内部”的运行时对象外，所有公开模型均为 Pydantic v2 冻结模型（`ConfigDict(frozen=True)`），禁止跨模块使用临时字典/元组替代契约；枚举使用 `StrEnum` 或 `Literal`。

## 1. 配置与提供方

### 1.1 `LLMSettings`（冻结）

| 字段 | 类型 | 必填 | 默认 | 校验 / 说明 |
| --- | --- | --- | --- | --- |
| `provider` | `str` | 否 | `"openai"` | 去首尾空白并转小写，非空；可用性由提供方注册表校验 |
| `model` | `str` | 是 | — | 非空；来自 `LLM_MODEL` |
| `base_url` | `str` | 是 | — | 非空；来自 `LLM_BASE_URL` |
| `api_key` | `SecretStr` | 是 | — | 来自 `LLM_API_KEY`；`repr`/错误/追踪不暴露值 |
| `timeout_seconds` | `float` | 否 | `30.0` | `> 0` 且有限；来自 `LLM_TIMEOUT_SECONDS` |
| `default_max_iterations` | `int` | 否 | `25` | `>= 1`；来自 `LLM_MAX_ITERATIONS` |
| `history_max_messages` | `int` | 否 | `50` | `>= 1`；来自 `LLM_HISTORY_MAX_MESSAGES` |
| `tool_timeout_seconds` | `float` | 否 | `10.0` | `> 0` 且有限；来自 `LLM_TOOL_TIMEOUT_SECONDS` |

环境变量失败语义：缺失或空白必填变量抛出 `LLMConfigurationError` 并包含变量名；数值解析失败/越界同样报出变量名，错误消息不包含任何环境变量值或密钥。`LLM_PROVIDER` 值未知/不受支持在模型创建或能力解析阶段抛出 `LLMUnsupportedProviderError`，消息列出已注册可用提供方（`openai`）与原因；`gemini` 为已知但不受支持项。

### 1.2 `ProviderCapability`（`StrEnum`）

`TOOL_CALLING = "tool_calling"`、`STRUCTURED_OUTPUT = "structured_output"`、`STREAMING = "streaming"`、`TIMEOUT = "timeout"`。

### 1.3 `ProviderCapabilities`（冻结）

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `provider_id` | `str` | — | 非空、小写规范化；与注册标识一致 |
| `supported` | `bool` | `True` | 该提供方是否可实际创建模型；`False` 表示已知但不受支持 |
| `supports_tool_calling` | `bool` | `False` | 是否支持工具调用 / Agent |
| `supports_structured_output` | `bool` | `False` | 是否支持结构化输出 |
| `supports_streaming` | `bool` | `False` | 是否支持流式输出 |
| `supports_timeout` | `bool` | `False` | 适配器是否应用显式超时 |
| `reason` | `str \| None` | `None` | 不支持/受限原因（`supported=False` 时必填） |
| `alternative` | `str \| None` | `None` | 替代方案/建议 |

不变量：`supported=False` 时四项 `supports_*` 必须为 `False` 且 `reason` 非空；`provider_id` 与注册标识不一致时一致性检查失败。内置值：`openai` 为 `supported=True` 且四项能力均为 `True`（模型构造传入 `timeout`、`max_retries=0`、`stream_usage=True`）；`gemini` 为 `supported=False`，能力均为 `False`，`reason` 说明 `langchain-gemini 0.1.1` 无模型实现，`alternative` 建议使用 `openai` 或修订宪法后单独立项。

超时能力语义：模型创建与能力解析（`create_llm`、客户端调用、`AgentService` 构造）要求 `supports_timeout=True`；声明为 `False` 的提供方抛 `LLMUnsupportedCapabilityError`，不得静默忽略超时配置。

### 1.4 一致性报告（冻结）

- `ProviderConformanceCheckResult`：`name: str`（非空）、`passed: bool`、`message: str`（非空）。
- `ProviderConformanceReport`：`provider_id: str`（非空）、`results: list[ProviderConformanceCheckResult]`；只读属性 `passed: bool`（非空且全部通过）、`failed_names: list[str]`。

### 1.5 MCP 工具源配置与适配器契约（冻结）
`McpTransport = StrEnum("stdio", "http", "sse")`。

`McpServerConfig`（冻结，`hide_input_in_errors=True`，`extra="forbid"`，`env`/`headers`/`tool_declarations` 为不可变映射）：

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `server_id` | `str` | — | 字母数字开头，允许 `_`、`-`；去首尾空白；唯一 |
| `transport` | `McpTransport` | — | `stdio` / `http` / `sse`；与传输字段互斥 |
| `enabled` | `bool` | `True` | 禁用的服务端不构造适配器 |
| `command` / `args` / `cwd` | `str \| None` / `tuple[str, ...]` / `str \| None` | `None` / `()` / `None` | stdio 必填 `command`；`command`/`cwd` 去空白；`args` 不允许空白项 |
| `env` | `Mapping[str, SecretStr]` | `{}` | stdio 环境变量；名称去空白后唯一、值非空白；不可变映射 |
| `url` | `str \| None` | `None` | http/sse 必填；`http`/`https`、合法主机名、1-65535 端口、无内嵌凭据/空白 |
| `headers` | `Mapping[str, SecretStr]` | `{}` | http/sse 请求头；规则同 `env`；不能用于 stdio |
| `timeout_seconds` | `float` | `30.0` | `> 0` 且有限，拒绝布尔值；覆盖发现完整阶段与单次工具调用 |
| `allowed_tools` | `frozenset[str] \| None` | `None` | 原始 MCP 工具名允许集合；`None` 不限制 |
| `denied_tools` | `frozenset[str]` | `frozenset()` | 原始工具名禁止集合，优先于 `allowed_tools` |
| `tool_declarations` | `Mapping[str, ToolDeclaration]` | `{}` | 按原始工具名覆盖声明；名称去空白后唯一；不可变映射 |
| `trust_read_only_hints` | `bool` | `False` | 是否信任 `annotations.readOnlyHint`/`read_only_hint`；默认不信任 |

`McpSettings`（冻结，`extra="forbid"`）：`servers: tuple[McpServerConfig, ...]`，`server_id` 在集合内唯一。`MCP_SERVERS` JSON 支持 `{"server_id": {...}}` 对象映射（自动填充并校验 `server_id`）或对象数组。

适配器协议：`McpAdapter` 要求 `async list_tools() -> Sequence[BaseTool]`，返回项须为 `StructuredTool`（非 `StructuredTool` 在发现阶段抛 `LLMMcpError`）；`McpAdapterFactory = Callable[[McpServerConfig], McpAdapter]`；`build_mcp_adapter(config) -> McpAdapter` 懒加载官方 `langchain.mcp.MCPAdapter`。`McpToolProvider.get_tools()` 仅处理启用服务端，按原始名过滤、命名空间化为 `server_id__tool`（超 64 字符追加稳定哈希后缀），冲突抛 `LLMMcpError`；转换工具保留描述/schema/`mcp` 元数据，写入 `metadata["maple_mcp"]={"server_id","original_name","transport"}` 与 `maple_tool_declaration`。

### 1.6 Agent 一致性与通用验证报告（冻结）

- `AgentConformanceCheckResult`：`name: str`（非空）、`passed: bool`、`message: str`（非空）、`duration_ms: float | None`（非负，默认 `None`）、`error_type: str | None`（失败异常类型名，默认 `None`）、`error_category: LLMErrorCategory | None`（失败 LLM 错误类别，默认 `None`）、`retryable: bool | None`（失败是否可重试，默认 `None`）。
- 不变量：`passed=True` 时三项错误诊断字段均为 `None`；`retryable` 非 `None` 时必须同时提供 `error_category`；旧调用方仅提供 `name`/`passed`/`message` 保持兼容。
- `AgentConformanceReport`：`model: str | None`、`provider: str | None`、`results: list[AgentConformanceCheckResult]`；只读属性 `passed: bool`（结果非空且全部通过；空报告为 `False`）、`failed_names: list[str]`、`passed_count: int`、`failed_count: int`；方法 `failures() -> list[AgentConformanceCheckResult]`。
- 兼容别名：`maple.llm.verification` 中 `CheckResult = AgentConformanceCheckResult`、`VerificationReport = AgentConformanceReport`；`CheckSuite` 构造校验异常项并抛 `LLMValidationError`，检查只能返回 `str | None`（其他返回值记为 `LLMValidationError` 失败），每项结果均填充 `duration_ms`。
- `AgentConformanceRunner` 共 21 项检查，按 `offline`（9 项）与 `live`（12 项）分组；`include`/`exclude` 仅接受已知检查名称序列，`groups` 仅接受 `"offline"`/`"live"`，非法参数抛 `LLMValidationError`；`exclude` 优先于 `include`，过滤为空得到空报告（`passed=False`）。

## 2. 模型调用契约

### 2.1 `ChatMessage`（冻结，保留既有字段）

`role: Literal["user", "assistant", "system"]`，`content: str`（`min_length=1`）。保持既有契约不变。

### 2.2 `ChatRequest`（冻结，增量扩展）

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `prompt` | `str` | — | `min_length=1`，本次用户输入（既有字段） |
| `history` | `list[ChatMessage]` | `[]` | 历史消息（既有字段） |
| `system_prompt` | `str \| None` | `None` | 可选系统提示；非 `None` 时不得为纯空白，转换时置于消息列表最前 |

### 2.3 `TokenUsage`（冻结）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `input_tokens` | `int \| None` | 提供方报告时为非负整数 |
| `output_tokens` | `int \| None` | 同上 |
| `total_tokens` | `int \| None` | 同上；提供方未返回的字段保持 `None`，不猜测补全 |

### 2.4 `ChatResponse`（冻结，增量扩展且保持既有字段）

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `content` | `str` | — | 助手回复文本（既有字段） |
| `finish_reason` | `str \| None` | `None` | 取自提供方响应元数据；未知时为 `None` |
| `usage` | `TokenUsage \| None` | `None` | 提供方未返回用量时为 `None` |
| `model` | `str \| None` | `None` | 适用或可确定时的模型名 |
| `provider` | `str \| None` | `None` | 适用或可确定时的提供方标识 |

## 3. 工具契约

### 3.1 `ToolDeclaration`（冻结）

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `side_effect` | `bool` | `True` | 是否产生副作用；未声明的工具按 `True`（潜在副作用）处理 |
| `required_scopes` | `tuple[str, ...]` | `()` | 执行工具所需授权范围；元素去空白、非空、去重 |

声明载体：`declare_tool(tool, *, side_effect=True, required_scopes=())` 将声明写入 `BaseTool.metadata` 的约定键；`ToolRegistry.register(tool, declaration=None)` 优先使用显式声明，其次读取元数据，均缺失时使用默认 `ToolDeclaration()`。

### 3.2 `ToolPolicy`（冻结）

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `allowed_tools` | `frozenset[str] \| None` | `None` | 为 `None` 表示除拒绝列表外均可使用；否则仅允许列出的工具名 |
| `denied_tools` | `frozenset[str]` | `frozenset()` | 显式禁止的工具名 |
| `granted_scopes` | `frozenset[str]` | `frozenset()` | 调用方已授予的权限范围 |

判定：工具名在 `denied_tools`、不在 `allowed_tools`（非 `None` 时）、或 `required_scopes` 不全是 `granted_scopes` 子集时，视为策略禁止。策略禁止的工具不得提供给 Agent，直接调用抛出 `LLMToolPermissionError`。

### 3.3 `ToolResult`（冻结，保留既有字段并扩展）

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `tool_name` | `str` | — | `min_length=1`（既有字段） |
| `content` | `str` | — | 工具输出文本或脱敏后的安全错误消息（既有字段） |
| `is_error` | `bool` | `False` | 是否为失败结果（既有字段） |
| `tool_call_id` | `str \| None` | `None` | 来自模型工具调用时的调用标识 |
| `error_category` | `LLMErrorCategory \| None` | `None` | 失败时必填（`is_error=True` 时非 `None`） |
| `retryable` | `bool` | `False` | 失败时来自原始 `LLMError.retryable`（超时/连接类为 `True`）；成功结果必须为 `False` |
| `duration_ms` | `float \| None` | `None` | 耗时（非负，毫秒） |

不变量：`is_error=True` 时 `error_category` 非空；`is_error=False` 时 `retryable` 必须为 `False`；错误 `content` 不含原始异常文本、内部路径或密钥；`ToolMessage.artifact` 与 `tool_call` 追踪同步携带 `retryable`。

### 3.4 `ToolCallRecord`（冻结）

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `tool_name` | `str` | — | `min_length=1` |
| `tool_call_id` | `str` | — | `min_length=1` |
| `arguments_summary` | `str` | — | 安全截断的参数摘要（限定长度，避免完整敏感参数） |
| `status` | `Literal["success", "error", "pending_approval", "rejected"]` | — | 与 `ToolResult/审批` 状态一致 |
| `result_summary` | `str \| None` | `None` | 成功/错误结果摘要（脱敏截断） |
| `error_category` | `LLMErrorCategory \| None` | `None` | `status in {"error","rejected"}` 时非空 |
| `duration_ms` | `float \| None` | `None` | 可获取时记录 |

## 4. 审批契约

### 4.1 `ApprovalRequest`（冻结）

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `tool_name` | `str` | — | `min_length=1` |
| `tool_call_id` | `str` | — | `min_length=1`；按 `action_requests` 顺序匹配前一条 `AIMessage.tool_calls` 还原 |
| `arguments_summary` | `str` | — | 参数摘要（安全截断） |
| `status` | `Literal["pending"]` | `"pending"` | 待审批；决定结果由恢复请求/响应体现 |

### 4.2 `ApprovalDecision`（冻结）

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `tool_call_id` | `str` | — | `min_length=1`；必须匹配一个待审批项 |
| `decision` | `Literal["approve", "reject"]` | — | 仅批准/拒绝，不支持编辑或代答 |
| `reason` | `str \| None` | `None` | 拒绝原因（可选）；不进入敏感日志 |

`ApprovalDecisionType = Literal["approve", "reject"]`。`ApprovalDecision.for_pending(pending_approvals, *, approve, reason=None)` 为全部待审批项生成统一 `approve`/`reject` 决定（批准时 `reason=None`，拒绝时使用传入原因）。恢复校验：决定列表必须与当前待审批项按 `tool_call_id` 一一对应，缺少、重复或未知 ID 抛出 `LLMValidationError`；无待审批会话或重复恢复抛出 `LLMSessionError`。

## 5. Agent 与会话契约

### 5.1 `AgentRunStatus`

`Literal["completed", "awaiting_approval"]`。

### 5.2 `AgentResponse`（冻结；泛型参数为结构化结果类型，未配置时为 `BaseModel | None`）

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `content` | `str` | `""` | 最终助手回复文本；等待审批时可为空 |
| `status` | `AgentRunStatus` | `"completed"` | 运行状态 |
| `session_id` | `str \| None` | `None` | 请求的会话标识 |
| `tool_calls` | `list[ToolCallRecord]` | `[]` | 本次运行按顺序记录的工具调用 |
| `pending_approvals` | `list[ApprovalRequest]` | `[]` | 仅 `awaiting_approval` 时非空 |
| `structured_output` | 泛型结果类型 \| `None` | `None` | 配置 `response_model` 时返回经校验的强类型实例 |
| `finish_reason` | `str \| None` | `None` | 最后一条助手消息的结束原因（可获取时） |
| `usage` | `TokenUsage \| None` | `None` | 本次运行新生成消息的用量聚合；无报告时为 `None` |
| `model` | `str \| None` | `None` | 可确定的模型名 |
| `provider` | `str \| None` | `None` | 可确定的提供方标识 |

不变量：`status="awaiting_approval"` 时 `pending_approvals` 非空且对应 `tool_calls` 中存在 `pending_approval` 记录；`status="completed"` 时 `pending_approvals` 为空；`structured_output` 为 `response_model` 的实例或 `None`。配置 `response_model` 且运行成功时，`structured_output` 为权威结构化结果，`content` 保留最后助手消息文本（通常为空字符串），两者允许并存。描述见 [contracts/llm-capability-contract.md](./contracts/llm-capability-contract.md)。

### 5.3 `SessionState`（冻结）

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `session_id` | `str` | — | 非空 |
| `messages` | `list[dict[str, Any]]` | `[]` | `messages_to_dict` 序列化的 LangChain 消息；可按上限裁剪 |
| `pending_approvals` | `list[ApprovalRequest]` | `[]` | 当前待审批项；完成/拒绝后清空 |

### 5.4 `SessionStore` 协议与参考实现（内部/扩展边界）

- 协议方法：`load(session_id: str) -> SessionState | None`、`save(state: SessionState) -> None`、`delete(session_id: str) -> None`。
- 参考实现 `InMemorySessionStore`：线程安全字典存储、写入/读取复制状态（不可变模型），零外部依赖；不是跨进程持久化存储。
- 服务内部待审批 continuation（内部运行时对象，不跨进程）：`session_id`、编译后的 Agent 图、局部 `InMemorySaver`、线程配置、输入消息数、待审批请求及原始工具调用映射、来源配置；保存在 `AgentService` 实例内存中并加锁。

### 5.5 会话状态迁移与并发

- `不存在 --run(session_id)--> 处理中 --完成--> completed（持久化裁剪后消息）`
- `处理中 --命中副作用工具--> awaiting_approval（保存中断前消息与待审批项，继续状态保存在服务内存）`
- `awaiting_approval --resume(批准/拒绝)--> 处理中`；若再次命中新副作用工具可再次进入 `awaiting_approval`；最终 `completed` 后清空待审批并持久化。
- `处理中 --失败（上限/超时/取消等）-->` 不覆盖既有会话消息（原会话状态保持可用）；释放本次运行资源与活动会话标记。
- `awaiting_approval --resume 失败（上限/超时/取消/模型异常）-->` 保留待审批 continuation 与 `SessionState.pending_approvals`，释放活动会话标记；重试必须以相同批准/拒绝决定恢复（决定变化抛 `LLMValidationError`），批准工具至多执行一次；仅在完成或进入新审批轮次时清除/替换待审批状态。
- 无 `session_id` 命中副作用工具：无法暂停/恢复，直接抛 `LLMApprovalRequiredError`；带 `session_id` 才进入 `awaiting_approval`。
- 会话状态存在 `pending_approvals` 但服务无对应 continuation（如进程重启）时，拒绝新 `run`/`stream` 并抛 `LLMSessionError`，避免使用含悬挂工具调用的历史继续调用模型。
- 并发：同一 `AgentService` 实例中同一 `session_id` 已有进行中的 `run`/`resume`/`stream` 时，新的并发请求快速失败并抛出 `LLMSessionError`；不同会话独立。
- 历史合并：存在会话存储时，有效历史 = 已存消息 + `request.history`；不存在时 = `request.history`；末尾追加当前 `HumanMessage(prompt)`。每轮保存前按 `history_max_messages` 以消息/工具调用组为原子块裁剪最旧内容，始终保留当前轮输入及完整工具调用配对；失败不保存部分消息。

## 6. 流式事件契约

| 模型 | 字段 | 说明 |
| --- | --- | --- |
| `TextDeltaEvent` | `type: Literal["text_delta"]="text_delta"`、`text: str` | 模型增量文本（非空块） |
| `ToolStartEvent` | `type="tool_start"`、`tool_name`、`tool_call_id`、`arguments_summary` | 模型请求工具调用、工具开始执行前 |
| `ToolResultEvent` | `type="tool_result"`、`tool_name`、`tool_call_id`、`status: Literal["success","error"]`、`content_summary`、`error_category: LLMErrorCategory \| None` | 单个工具结果（与调用标识配对） |
| `ApprovalRequiredEvent` | `type="approval_required"`、`pending_approvals: list[ApprovalRequest]` | Agent 流因副作用工具暂停 |
| `ChatCompletedEvent` | `type="chat_completed"`、`response: ChatResponse` | 流式对话结束，含聚合内容/结束原因/用量 |
| `AgentCompletedEvent` | `type="agent_completed"`、`response: AgentResponse` | 流式 Agent 完成，与非流式结果语义一致 |

类型别名：`ChatStreamEvent = TextDeltaEvent | ChatCompletedEvent`；`AgentStreamEvent = TextDeltaEvent | ToolStartEvent | ToolResultEvent | ApprovalRequiredEvent | AgentCompletedEvent`。不变量：每个工具结果事件必须匹配此前某个工具开始事件的 `tool_call_id`；流结束时恰有一个完成事件或（审批暂停时）一个待审批事件；取消后不再产出事件。

## 7. 错误对象与类别

`LLMError` 基类：`category: LLMErrorCategory`、`default_retryable: bool`、实例属性 `message: str`、`retryable: bool`（构造可覆盖）、`context: Mapping[str, str]`（安全上下文标识，脱敏）。`__str__` 返回安全消息；原始异常仅通过 `raise ... from exc` 作为原因保留，不进入 `str(error)` / 日志 / 追踪。

| 错误类 | 类别 | 默认 `retryable` | 使用场景 |
| --- | --- | --- | --- |
| `LLMConfigurationError` | `configuration` | `False` | 缺失/非法配置或环境变量、未知配置参数 |
| `LLMMissingDependencyError` | `missing_dependency` | `False` | 提供方适配器或 MCP 可选依赖运行时依赖缺失（`ImportError`） |
| `LLMUnsupportedProviderError` | `unsupported_capability` | `False` | 未注册或已知不受支持提供方（含 Gemini） |
| `LLMUnsupportedCapabilityError` | `unsupported_capability` | `False` | 请求提供方未声明支持的结构化/流式/工具能力 |
| `LLMValidationError` | `validation` | `False` | 请求/参数/审批决定校验失败 |
| `LLMAuthenticationError` | `authentication` | `False` | 模型服务认证/授权失败 |
| `LLMRateLimitError` | `rate_limit` | `True` | 限流/配额短期超限 |
| `LLMTimeoutError` | `timeout` | `True` | 模型或工具调用超时 |
| `LLMConnectionError` | `connection` | `True` | 网络/连接失败 |
| `LLMServerError` | `server_error` | `True` | 提供方 5xx / 服务端故障 |
| `LLMProviderError` | `provider` | `False` | 未归类提供方失败兜底 |
| `LLMContentPolicyError` | `content_policy` | `False` | 内容策略/安全过滤拒绝 |
| `LLMStructuredOutputError` | `structured_output` | `True` | 模型结构化输出无法解析或不符合模式 |
| `LLMToolError` | `tool` | `False` | 工具域错误基类（未找到/重复/权限/执行策略） |
| `LLMToolNotFoundError` / `LLMDuplicateToolError` / `LLMToolPermissionError` | `tool` | `False` | 未知工具 / 重复注册 / 策略或范围禁止 |
| `LLMAgentLimitError` | `agent_limit` | `False` | 达到迭代/递归上限 |
| `LLMApprovalRequiredError` | `approval` | `False` | 旧兼容入口遇到需要审批的副作用工具 |
| `LLMCancelledError` | `cancelled` | `False` | 调用取消 |
| `LLMSessionError` | `session` | `False` | 会话并发冲突、未知会话、无待审批/重复恢复 |
| `LLMTracingError` | `observability` | `False` | 追踪鉴权/刷新失败 |
| `LLMMcpError` | `mcp` | `False` | MCP 适配器/传输初始化、工具发现或调用失败（含名称冲突） |
| `LLMMcpConnectionError` | `mcp` | `True` | MCP 服务端或工具连接失败（网络/进程管道不可用） |

## 8. 关系摘要

- `LLMSettings` 由 `ProviderRegistry.create_model` 消费，产出 `BaseChatModel` 与 `ProviderCapabilities`。
- `ChatRequest` → `ChatResponse` / `ChatStreamEvent`；`ChatResponse.usage` 与 `AgentResponse.usage` 为 `TokenUsage`。
- `AgentService` 持有 `ToolRegistry`（`ToolDeclaration`/`ToolPolicy`）与 `SessionStore`（`SessionState`），运行产出 `AgentResponse`（含 `ToolCallRecord`、`ApprovalRequest`）及 `AgentStreamEvent`。
- `ApprovalDecision` 与待审批 `ApprovalRequest` 按 `tool_call_id` 一一对应；`ToolResult.error_category`、`ToolCallRecord.error_category`、`ToolResultEvent.error_category` 均引用 `LLMErrorCategory`。
- 所有失败最终映射到 `LLMError` 层次或其派生的结构化结果字段，不出现裸 `ValueError`/`RuntimeError`/SDK 异常跨越公开边界。
