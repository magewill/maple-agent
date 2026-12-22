# Research: Agent 与 LLM 能力补齐与完善

**Feature**: `01-agent-llm-capabilities` | **Date**: 2026-12-20 | **Plan**: [plan.md](./plan.md)

本文件记录实现方案的关键技术决策、依据、被否决的备选方案，以及第三方库语义的本地探针证据。所有未知项均由规格、澄清结论与仓库约束关闭，无遗留未决澄清项。

## 环境与探针基线

本地虚拟环境实测版本（2026-12-20）：`langchain 1.7.0`、`langchain-core 1.9.5`、`langchain-openai 1.8.11`、`langgraph 1.3.5`、`langfuse 5.3.0`、`pydantic 2.14.4`；`langchain-gemini 0.1.1` 的 `langchain_gemini/__init__.py` 为 0 字节空模块。以下结论均通过最小 Python 探针实测，而非依据类名或记忆推断：

- `langchain.agents.create_agent` 签名包含 `model`、`tools`、`system_prompt`、`middleware`、`response_format`、`checkpointer`、`context_schema` 等参数；`AgentState` 字段为 `messages`、`jump_to`、`structured_response`。
- `langchain.agents.middleware` 提供 `HumanInTheLoopMiddleware`、`ToolErrorMiddleware`、`ToolRetryMiddleware`、`ToolCallLimitMiddleware`、`ModelCallLimitMiddleware`、`SummarizationMiddleware`、`ContextEditingMiddleware` 等；`AgentMiddleware` 支持 `before_model`/`after_model`/`wrap_model_call`/`wrap_tool_call` 及异步对应钩子；`ToolCallRequest` 含 `tool_call`、`tool`、`state`、`runtime`。
- 使用 `Thread` + `InMemorySaver` 跑两轮调用：第二轮返回的历史包含第一轮全部消息（5 条），说明 checkpointer 作为会话存储会使状态无界增长。
- 使用 `HumanInTheLoopMiddleware(interrupt_on={"mutate": True})`：调用返回 `messages` 与 `__interrupt__`；中断值为 `{'action_requests': [{'name', 'args', 'description'}], 'review_configs': [{'action_name', 'allowed_decisions'}]}`，其中 `ActionRequest` 不含 `tool_call_id`；恢复需 `Command(resume={"decisions": [{"type": "approve"}]})`；拒绝决策产生 `ToolMessage(status="error", content="User rejected the tool call for `mutate` with reason: ...")`。`InterruptOnConfig` 支持 `allowed_decisions` 限定为 `["approve", "reject"]`。
- 流式探针：`compiled.stream(..., stream_mode=["updates", "messages"])` 产生 `(mode, chunk)` 序列；`messages` 模式为 `(BaseMessageChunk, metadata)`，`metadata["langgraph_node"]` 为 `model`/`tools`；`updates` 模式为节点更新字典；中断时 `updates` 出现 `{'__interrupt__': (...)}`，且 `compiled.get_state(config).values` 与 `.interrupts` 可读取最终状态与待审批中断。
- 工具异常探针：`create_agent` 内置 ToolNode 不会捕获普通工具异常（`RuntimeError("secret ... token=...")` 原样向上抛出）；`ToolException` 仅在工具 `handle_tool_error=True` 时转为 `ToolMessage(status="error")`；工具直接返回 `ToolMessage` 时 ToolNode 沿用其 `tool_call_id`（未注入正确 ID 会破坏配对）。
- 结构化输出探针：`create_agent(response_format=ToolStrategy(Person))` 会向模型绑定名为 `Person` 的合成 `StructuredTool`，成功时结果包含 `structured_response`（`Person` 实例）及一条 `ToolMessage("Returning structured response: ...")`；未返回结构化调用会持续循环直至 `GraphRecursionError`。
- 迭代上限探针：持续请求工具的模型在 `config={"recursion_limit": N}` 下抛出 `langgraph.errors.GraphRecursionError`；`ToolCallLimitMiddleware(run_limit=..., exit_behavior="error")` 可抛出 `ToolCallLimitExceededError`，但会改变现有 `max_iterations` 到 `recursion_limit` 的映射语义。
- 消息序列化探针：`langchain_core.messages.messages_to_dict` / `messages_from_dict` 可完整往返 `HumanMessage`、带 `tool_calls` 的 `AIMessage` 与带 `tool_call_id`/`status` 的 `ToolMessage`。
- `ChatOpenAI` 字段包含 `timeout`、`max_retries`、`temperature`、`stream_usage`（默认均为 `None`）；`openai` SDK 提供 `APITimeoutError`、`RateLimitError`、`AuthenticationError`、`PermissionDeniedError`、`APIConnectionError`、`APIStatusError`、`BadRequestError`、`InternalServerError`、`ContentFilterFinishReasonError` 等异常。
- 内置假模型 `GenericFakeChatModel` 未实现 `bind_tools`，直接用于 `create_agent` 会抛 `NotImplementedError`；测试需提供自定义假 `BaseChatModel`（实现 `bind_tools`、`_generate`/`_stream` 与异步方法）。
- 既有 RAG 测试基线（8 个 `tests/test_rag_*.py`，共 66 个用例）通过 `monkeypatch` 替换 `maple.llm.tracing.load_env`、`maple.llm.config.load_env` 与 `service_module.trace`，因此 `src/maple/llm/tracing.py` 的 `trace` 调用签名与 `load_env` 符号必须保持兼容。

## Decision 1: 提供方采用协议 + 注册表 + 懒加载适配器，Gemini 明确拒绝

- **Decision**: 新增 `src/maple/llm/provider.py`（`ProviderAdapter` 协议与能力判定辅助）、`src/maple/llm/registry.py`（`ProviderRegistry`）、`src/maple/llm/providers/`（`openai.py` 适配器与 `gemini.py` 不支持声明）、`src/maple/llm/conformance.py`（可复用提供方一致性检查），由 `factory.py` 组合内置注册并提供 `create_llm(settings=None, *, registry=None)` 与能力查询；`LLM_PROVIDER=gemini` 在模型创建/能力解析阶段抛出 `LLMUnsupportedProviderError`，列出可用提供方与原因，不导入 `langchain_gemini`、不新增依赖；未注册提供方快速失败并列出已注册可用提供方；适配器懒加载，`ImportError`/`ModuleNotFoundError` 映射为 `LLMMissingDependencyError`。
- **Rationale**: 满足 FR-004/005/027 与宪法 VIII 的插件契约要求；与 `src/maple/rag` 的 `BackendRegistry`/`factory` 形态一致；OpenAI 为内置参考实现，Gemini 收敛为已知不支持项并登记手册；新增提供方只需实现协议、登记并获得一致性检查。
- **Alternatives considered**:
  - 在 `factory.py` 用 `if provider == ...` 硬编码分支：不满足“提供方可扩展且调用方不改动”，新增提供方要改工厂与测试。
  - 实现真实 Gemini 集成（改用其他 SDK 或等待 `langchain-gemini` 可用）：澄清结论选择 B，且在未修订宪法依赖约束前不可引入替代 SDK；单独立项处理。
  - 从配置中彻底移除 `gemini` 枚举：无法给出“已知但不受支持”的明确原因与替代建议；澄清选择保留该已知项并快速拒绝。

## Decision 2: 统一类型化错误契约与提供方异常分类

- **Decision**: 新增 `src/maple/llm/errors.py`：`LLMErrorCategory` 与 `LLMError` 基类（`category`、`default_retryable`、可选 `retryable` 覆盖、`context` 安全标识）；子类覆盖配置、依赖缺失、能力/提供方不支持、校验、认证、限流、超时、连接、服务端、提供方兜底、内容策略、结构化输出、工具、Agent 上限、取消、会话/审批、追踪错误。提供方适配器提供 `classify_error(exc) -> LLMError`，将 OpenAI 超时/限流/认证/连接/5xx/内容策略/其他错误映射到对应类别并设置 `retryable`；`raise ... from exc` 保留原因链，对外消息不含原始异常细节与密钥。`ChatOpenAI` 构造显式传入 `timeout=settings.timeout_seconds` 与 `max_retries=0`（重试交由调用方按 `retryable` 决定，符合范围约定）。
- **Rationale**: 收敛宪法已知偏差 D-1；满足 FR-007/008 与原则 X；统一机器可读类别使客户端、Agent、工具与追踪共享同一语义；错误消息不泄露内部路径或密钥。
- **Alternatives considered**:
  - 继续使用 `ValueError`/`RuntimeError`：违反 D-1 与原则 X，无法携带类别/可重试标记。
  - 在 `client.py` 内直接捕获 OpenAI SDK 异常：使核心调用层耦合厂商 SDK，违反原则 VIII；由适配器边界分类更清晰。
  - 开启 SDK 自动重试：范围约定自动重试不在本次范围；显式关闭并仅暴露 `retryable`。

## Decision 3: `AgentService` 作为唯一 Agent 编排入口，兼容包装保留旧函数

- **Decision**: 在 `src/maple/llm/agent.py` 新增 `AgentService`（沿用 `*Service` 命名）负责编译/运行 Agent、会话、审批恢复与流式事件；`run`/`arun`/`resume`/`aresume`/`stream`/`astream` 方法使用 `create_agent` 与 `system_prompt` 构造，按配置启用 `HumanInTheLoopMiddleware`、工具安全中间件；如配置了 `response_model` 则 `response_format=ToolStrategy(response_model)`；`recursion_limit=max_iterations` 保持不变，捕获 `GraphRecursionError` 翻译为 `LLMAgentLimitError`。既有的 `chat_with_tools(...)` 保留原签名与 `ChatResponse` 返回类型，作为兼容包装委托 `AgentService.run`；若运行停在等待审批，旧包装抛出 `LLMApprovalRequiredError` 引导使用 `AgentService`，避免静默返回空成功。
- **Rationale**: 满足 FR-009~014、024；单一 Agent 构造路径与认证；兼容既有示例/调用方；`AgentService` 显式持有工具注册表、模型/能力、配置、会话存储与回调，避免模块级可变状态。
- **Alternatives considered**:
  - 增加一组并行顶层 `run_agent` 自由函数并修改 `chat_with_tools` 返回新类型：破坏既有返回契约，且形成多个 Agent 入口，违反“单一机制”。
  - 用 `ToolCallLimitMiddleware` 替换 `recursion_limit`：会改变现有 `max_iterations` 映射语义并引入额外异常类型；保留既有映射并将 `GraphRecursionError` 统一翻译即可。
  - 使用 `ProviderStrategy` 原生结构化输出：依赖各提供方原生支持，跨提供方一致性差且离线假模型难验证；`ToolStrategy` 已验证可离线工作并返回 `structured_response`。

## Decision 4: 会话状态采用自有 `SessionStore` + 每轮裁剪，单次运行动态 checkpointer 仅承载中断

- **Decision**: 新增 `src/maple/llm/session.py`：`SessionStore` 协议（`load`/`save`/`delete`）与线程安全的 `InMemorySessionStore` 参考实现；`SessionState`（Pydantic 冻结模型）保存 `session_id`、经 `messages_to_dict` 序列化的消息列表、待审批请求列表；每轮执行前从存储加载历史（叠加 `request.history` 与当前提示），经 `trim_history(messages, history_max_messages)` 按“消息/工具调用组”原子块裁剪最旧内容，始终保留当前轮输入与完整工具调用配对；执行完成后把结果消息裁剪并保存回存储。每次 `run`/`stream` 使用新的局部 `InMemorySaver`，`thread_id` 为本次运行 ID；发生审批中断时把编译图/checkpointer/配置/待审批映射保存在服务实例的待处理会话表（加锁），`resume` 使用同一图与线程恢复，完成后保存最终消息并释放。同一服务实例对同一会话的并发 `run`/`resume` 通过活动会话集合拒绝并抛出 `LLMSessionError`；未知会话或已无待审批时 `resume` 抛出 `LLMSessionError`，确保重复恢复不重复执行工具。
- **Rationale**: 实测 checkpointer 跨轮累积全部历史会导致会话状态无界；自有存储便于按上限裁剪、保持工具配对完整，并提供明确可替换的持久化边界（FR-010/013）。LangGraph checkpointer 作为单次运行中断状态载体符合其设计用途；进程内重启丢失会话/待审批可按假设接受并在手册说明。
- **Alternatives considered**:
  - 全量使用 LangGraph checkpointer 作为多轮会话存储：状态无界、不可裁剪，且 `InMemorySaver` 非可替换的外部会话边界。
  - 每轮把完整历史传给模型并只裁剪模型输入（中间件裁剪）：会话存储仍无界，不满足“会话状态有界”的验收场景。
  - 使用 `SummarizationMiddleware` 自动摘要：需要额外模型调用且假设明确自动摘要不在范围。

## Decision 5: 副作用工具审批采用 `HumanInTheLoopMiddleware` 中断-恢复

- **Decision**: 根据 `ToolRegistry` 的声明（`side_effect` 为真或未声明默认按潜在副作用处理）生成 `interrupt_on` 映射，仅对需审批工具启用 `HumanInTheLoopMiddleware`，并为每个工具配置 `{"allowed_decisions": ["approve", "reject"]}`；首次运行命中待审批工具时返回 `AgentResponse(status="awaiting_approval", pending_approvals=[...])`，其中待审批项按中断值 `action_requests` 顺序匹配前一条 `AIMessage.tool_calls` 还原 `tool_name`、`tool_call_id` 与参数摘要；`resume(session_id, decisions)` 校验决定与待审批项一一对应后发送 `Command(resume={"decisions": [...]})`；拒绝的调用由 HITL 生成 error `ToolMessage` 交由模型继续，响应记录标记为 `rejected`；批准后同一次调用仅执行一次，再次恢复因待审批已清空而失败。不提供同步审批回调 API。
- **Rationale**: 实测 HITL 中间件原生支持暂停/恢复、按位置匹配决策、拒绝回执与多工具批处理；与 `AgentService` 的会话、流式和后续传输层兼容；符合澄清结论 A 与 FR-014。
- **Alternatives considered**:
  - 同步审批回调参数：无法跨请求边界保存待审批状态，且违反“不同时提供并行审批 API”的澄清结论与单一机制原则。
  - 自研中断状态机：重复实现 LangGraph interrupt/checkpointer 语义，成本高且易错。

## Decision 6: 工具安全执行边界：声明/策略、超时、脱敏与统一追踪

- **Decision**: `ToolRegistry` 继续位于 `src/maple/llm/tools/registry.py`，扩展 `ToolDeclaration(side_effect: bool = True, required_scopes: tuple[str, ...] = ())`、`ToolPolicy(allowed_tools=None, denied_tools=frozenset(), granted_scopes=frozenset())`、`declare_tool(...)` 辅助元数据写入、`ToolRegistry(default_timeout_seconds=..., policy=...)`、`register` 声明读取与 `invoke`/`ainvoke` 统一执行核心。未声明副作用的工具按 `side_effect=True` 处理；策略禁止/未授权范围的工具不提供给 Agent，直接调用抛 `LLMToolPermissionError`；未知工具抛 `LLMToolNotFoundError`，重复注册抛 `LLMDuplicateToolError`；参数校验或执行失败返回结构化 `ToolResult(is_error=True, error_category=...)`，消息脱敏（不含原始异常文本、内部路径或密钥）。超时：同步调用使用守护线程/线程池并 `future.result(timeout)`，超时后不等待工作线程（Python 无法强杀线程，`shutdown(wait=False)`，限制写入文档）；异步调用使用 `asyncio.wait_for` 取消协程。Agent 侧通过私有 `AgentMiddleware` 的 `wrap_tool_call`/`awrap_tool_call` 将工具调用委托给 `ToolRegistry` 的同一超时/策略/脱敏/追踪逻辑，并构造带正确 `tool_call_id` 与 `artifact={"error_category": ...}` 的 `ToolMessage(status="error")`；每次工具执行产生 `tool_call` 追踪记录。框架核心不内置业务工具；应用侧工具通过 `declare_tool` 显式声明副作用。
- **Rationale**: 实测 `create_agent` 对普通工具异常原样上抛（会泄露异常文本），因此必须在 Agent 路径增加受控边界；结构化 `ToolResult` 与 `ToolMessage.artifact` 保留错误类别供响应构建与测试断言；同步/异步共享一套规则满足 FR-015~018、025。
- **Alternatives considered**:
  - 仅使用 `ToolErrorMiddleware`：能阻止原始异常泄露，但缺少超时、策略、声明与工具级追踪/类别元数据，且不能覆盖直接 `ToolRegistry.invoke` 路径。
  - 仅包装工具为 guarded `BaseTool` 并依赖 `handle_tool_error`：无法自然携带错误类别与工具级追踪元数据，且工具异常在 ToolNode 中传播语义需额外约定；中间件更贴合 LangGraph 调用链并可复用请求中的 `tool_call_id`。
  - 让同步超时强杀线程：Python 标准线程不可强制终止；记录为已知限制并通过异步取消提供可取消路径。

## Decision 7: 流式与异步契约：图事件映射 + 统一事件模型

- **Decision**: `contracts.py` 定义明确流式事件模型：`TextDeltaEvent(text)`、`ToolStartEvent(tool_name, tool_call_id, arguments_summary)`、`ToolResultEvent(tool_name, tool_call_id, status, content_summary, error_category)`、`ApprovalRequiredEvent(pending_approvals)`、`ChatCompletedEvent(response)`、`AgentCompletedEvent(response)`；定义 `ChatStreamEvent` 与 `AgentStreamEvent` 类型别名。`client.py` 提供 `stream_chat`/`astream_chat`（基于模型 `stream`/`astream` 增量块，聚合最终 `ChatResponse`；不支持流式的提供方在输出前抛 `LLMUnsupportedCapabilityError`），`chat`/`achat`/`chat_structured`/`achat_structured` 原生同步/异步。`agent.py` 的 `stream`/`astream` 使用编译图 `stream(..., stream_mode=["updates","messages"])`/`astream`：`messages` 模式下 `model` 节点的文本块映射为文本增量、`tools` 节点 `ToolMessage` 映射为工具结果；`updates` 模式下模型节点的 `AIMessage.tool_calls` 映射为工具开始事件、`__interrupt__` 映射为待审批事件；流结束通过 `get_state` 构建最终 `AgentResponse`/中断结果并输出完成事件（中断时输出待审批事件并在手册说明后续用 `resume`）。取消/超时：异步内部调用使用 `asyncio.wait_for`（将超时转换为 `LLMTimeoutError`），在公共边界捕获 `asyncio.CancelledError` 后记录取消状态、释放资源并抛出 `LLMCancelledError`；流生成器在 `finally` 中关闭底层迭代/图流并刷新状态；同步迭代提前关闭时同样清理并在追踪中标记取消。
- **Rationale**: 实测流模式与中断输出形态允许单次遍历产生文本/工具/审批/完成事件；统一事件模型便于测试与未来 SSE 传输层复用；保留 `stream` 与 `astream` 原生支持避免在事件循环中阻塞。
- **Alternatives considered**:
  - 直接暴露 LangChain 原始消息块：调用方耦合框架内部结构，且难以区分工具开始/结果/审批事件；统一事件契约更稳定。
  - 仅提供同步流：不满足 FR-021/023 的异步与取消要求。
  - 把结构化输出也做流式：规格只要求对话与 Agent 流式，避免增加不必要的契约面。

## Decision 8: 可观测性与敏感信息策略

- **Decision**: 保留 `src/maple/llm/tracing.py` 现有公开函数签名（`trace`、`build_callbacks`、`flush_tracing`、`is_tracing_enabled`、`get_langfuse_handler`、`check_tracing_auth`），扩展 `trace` 上下文管理器以支持安全 `metadata` 与状态/错误类别/可重试标记/耗时/用量上报；无凭据或关闭时保持空操作；`check_tracing_auth` 失败改为 `LLMTracingError`（不包含原始异常敏感细节，保留 `__cause__`）。内容级输入输出记录由环境变量 `LLM_TRACE_CONTENT` 显式控制，默认 `false`（仅记录操作、提供方/模型、状态、错误类别/可重试、耗时、用量/计数、会话/工具标识与安全摘要）；设为 `true` 时对内容记录执行脱敏（屏蔽已配置 API Key/Langfuse 密钥值及相关敏感字段）后再上报；追踪输入默认不记录完整文档/向量/密钥。模型调用、结构化输出、Agent 运行/恢复、审批决策与每次工具执行分别创建追踪 span 并写入安全元数据；RAG 现有 `trace(...)` 调用方式与测试替身签名保持兼容。库模块日志统一使用 `logging`，不 `print`。
- **Rationale**: 满足 FR-019/020、原则 III/XI 与澄清后的内容策略；保留已有函数签名确保 RAG 测试基线无需修改断言即可通过；默认关闭内容记录符合新开关默认关闭与敏感信息保护约束。
- **Alternatives considered**:
  - 继续默认记录完整消息与系统提示：违反原则 XI 的原始查询文本限制，且缺少显式开关。
  - 新增观测服务/直连 Langfuse SDK：违反原则 III 的单一追踪抽象要求。
  - 改变 `trace` 返回类型/上下文协议：破坏 RAG 既有用法与测试替身。

## Decision 9: 测试与兼容策略

- **Decision**: 先恢复 `tests/conftest.py`（隔离 `maple.llm.config.load_env`、`maple.llm.tracing.load_env`、`maple.rag.config.load_env` 并清理全部 LLM/RAG/Langfuse 环境变量，含新增 `LLM_TIMEOUT_SECONDS`、`LLM_MAX_ITERATIONS`、`LLM_HISTORY_MAX_MESSAGES`、`LLM_TOOL_TIMEOUT_SECONDS`、`LLM_TRACE_CONTENT`）与 8 个既有 `tests/test_rag_*.py`，断言不改；新增 LLM/Agent 测试使用自定义假 `BaseChatModel`（支持 `bind_tools`、同步/异步、流式 chunk、usage 元数据、可控超时/异常/工具调用序列），并以真实 `create_agent`（非 mock）覆盖 Agent 循环、结构化输出、审批中断-恢复、流式与迭代上限；工具/追踪/会话存储使用测试替身覆盖异常与降级。`chat_with_tools` 兼容包装保持旧参数与 `ChatResponse` 返回，供既有调用方继续工作。
- **Rationale**: 满足 FR-024/025、D-4 澄清结论与宪法质量门禁；真实 `create_agent` + 假模型可在离线环境下验证真实执行路径；恢复 RAG 基线保护共享追踪与配置改动不破坏既有能力。
- **Alternatives considered**:
  - 只新增 LLM 测试不恢复 RAG 基线：澄清已选择 A 且 D-4 要求修改核心逻辑/共享抽象前恢复；不恢复无法证明共享追踪改动无回归。
  - 全部以 mock `create_agent` 测试：无法验证中间件、结构化输出与中断真实行为，不满足真实执行路径门禁。
  - 使用 `GenericFakeChatModel`：实测不支持 `bind_tools`，无法驱动真实 Agent 工具调用流。

## Decision 10: 文档交付覆盖 D-3

- **Decision**: 新增 `docs/llm开发手册.md`（用法、公开 API、配置项表含名称/默认值/必填/失败行为、错误类别与可重试语义、能力边界与不支持能力表含 Gemini 原因/替代、同步/异步/流式/审批/会话说明、验证命令）、`docs/rag开发手册.md`（依据既有 RAG 契约/config/quickstart 精炼整理，用于完整收敛 D-3 的 llm 与 rag 文档缺失）、`docs/README.md` 文档索引；更新 `README.md` 的能力表、依赖、入口点与文档索引。文档不描述未实现行为。
- **Rationale**: 满足 FR-026、原则 XII 与已知偏差 D-3；README 与 docs 索引同步。
- **Alternatives considered**:
  - 只写 LLM 手册：D-3 仍残留 RAG 手册缺失，README/docs 索引不完整。
  - 仅更新 README：不满足能力开发手册与配置表要求。

## Coverage Boundary

- 本次探针覆盖了 `create_agent` 参数与状态、`HumanInTheLoopMiddleware` 中断/恢复/拒绝、`ToolStrategy` 结构化输出、流式模式与中断输出、工具异常传播与 `ToolException`、`InMemorySaver` 多轮累积、消息序列化、`ChatOpenAI` 关键参数与 `openai` 异常类；未对真实 OpenAI 兼容网关、真实 Langfuse 网络上报或 `langchain-gemini` 做在线验证（规格禁止且 Gemini 已确定为不支持）。
- 同步工具超时无法强制终止已启动的 Python 线程，该限制将在开发手册与契约中明确说明；异步工具超时可取消协程。
- 不包含 MCP/Skill、HTTP/SSE 传输层、外部持久化会话存储、自动重试/熔断/多模型回退与多模态输入。
