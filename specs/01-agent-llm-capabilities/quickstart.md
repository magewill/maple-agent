# Quickstart: Agent 与 LLM 能力补齐与完善

**Feature**: `01-agent-llm-capabilities` | **Date**: 2026-12-20 | **Plan**: [plan.md](./plan.md)

本指南用于在本地离线验证本次实现是否满足规格与契约。全部验证不需要真实模型服务、Langfuse、网络、外部数据库或本地 `.env`。

## 前置条件

- 位于仓库根目录（含 `src/maple/llm/`、`src/maple/rag/`、`tests/`、`docs/`、`specs/01-agent-llm-capabilities/`）。
- 已安装 `uv`，依赖已同步（本次不新增依赖，必要时执行 `uv sync`）。
- 无需网络、无需外部服务、无需 `.env` 文件；所有凭据环境变量均可为空。

## 验证步骤

### 1. 确认产物与模块结构

```sh
ls specs/01-agent-llm-capabilities/
ls specs/01-agent-llm-capabilities/contracts/
ls src/maple/llm/ src/maple/llm/providers/ src/maple/llm/tools/
ls tests/ docs/
```

预期存在：`spec.md`、`plan.md`、`research.md`、`data-model.md`、`quickstart.md`、`contracts/llm-capability-contract.md`、`checklists/requirements.md`、`changes/INDEX.md`、`changes/CR-20261220-235010.md`、`history/README.md`；源码模块清单与 `plan.md` 中 `src/maple/llm/` 结构一致；`tests/` 含 `conftest.py` 与 8 个恢复的 `test_rag_*.py`；`docs/` 含 `README.md`、`llm开发手册.md`、`rag开发手册.md`。

### 2. 运行恢复的 RAG 契约测试基线（D-4）

```sh
uv run pytest tests/test_rag_*.py -q
```

预期：全部通过（8 个文件，共 66 个用例），且未改动既有断言；验证共享 `src/maple/llm/tracing.py` 与配置改动未破坏 RAG 行为。

### 3. 运行新增 LLM / Agent 离线测试

```sh
uv run pytest tests/test_llm_*.py -q
```

预期全部通过，覆盖：

- 配置与契约：`test_llm_config.py`（必填变量缺失/空白快速失败并报变量名、数值校验、`SecretStr` 不泄露、新配置默认值）、`test_llm_contracts.py`（冻结模型、默认值兼容、流式事件与审批/工具契约不变量）。
- 提供方与扩展：`test_llm_providers.py`（内置 OpenAI 能力声明、Gemini 明确拒绝并列出可用提供方且不新增依赖、未知提供方、部分能力替身提供方、缺失依赖映射、懒加载隔离、`run_provider_conformance` 通过）。
- 基础调用：`test_llm_client.py`（系统提示/历史顺序、结束原因与用量提取、结构化成功/非法结果报错、能力不支持拒绝、同步/异步一致、异常分类/可重试/脱敏/原因链）。
- 消息与裁剪：`test_llm_messages.py`（消息转换、序列化往返、用量仅聚合本次新消息、工具调用记录提取、历史裁剪保持当前轮与工具配对完整）。
- Agent 与会话：`test_llm_agent.py`（真实 `create_agent` + 假模型：多轮上下文延续、不同会话隔离、无会话标识无状态兼容、工具记录顺序/成功失败、结构化输出、迭代上限后会话仍可用、并发同会话拒绝、会话存储可替换）。
- 审批：`test_llm_approval.py`（副作用/未声明副作用工具中断返回待审批项（含工具名、调用标识、参数摘要）、批准后仅执行一次、拒绝不执行且记录 `rejected`、重复/未知审批决定报错且不重复执行、再次命中新副作用工具可再次中断）。
- 工具：`test_llm_tools.py`（只读/副作用/未声明声明语义、策略允许/拒绝/范围不足、未知/重复工具类型化错误、同步/异步超时、异常脱敏且不含内部路径/密钥、非法参数错误结果、多工具调用配对、演示工具声明与兼容）。
- 流式：`test_llm_streaming.py`（对话增量顺序与聚合结果一致、Agent 文本/工具开始/工具结果/完成事件、待审批事件、不支持流式提前拒绝、取消后停止输出与清理、异步流与同步流语义一致）。
- 追踪：`test_llm_tracing.py`（模型/Agent/工具/审批 span 的安全元数据、失败/超时/取消/等待审批状态与错误类别、无凭据空操作降级、`LLM_TRACE_CONTENT` 默认不记录正文、开启后脱敏密钥、`check_tracing_auth` 失败类型化且脱敏）。
- 兼容：`test_llm_compat.py`（既有公开导出与 `chat`/`chat_structured`/`chat_with_tools` 调用方式可用、`chat_with_tools` 遇待审批抛 `LLMApprovalRequiredError`、示例入口流程可运行）。

### 4. 验证离线与无 `.env` 约束

```sh
env -u LLM_PROVIDER -u LLM_MODEL -u LLM_BASE_URL -u LLM_API_KEY \
    -u LLM_TIMEOUT_SECONDS -u LLM_MAX_ITERATIONS -u LLM_HISTORY_MAX_MESSAGES \
    -u LLM_TOOL_TIMEOUT_SECONDS -u LLM_TRACE_CONTENT \
    -u LANGFUSE_PUBLIC_KEY -u LANGFUSE_SECRET_KEY -u LANGFUSE_BASE_URL \
    -u RAG_BACKEND -u RAG_EMBEDDING_DIMENSION \
    uv run pytest -q
```

预期：全量测试通过；测试夹具隔离 `load_env` 与环境变量，不读取本地 `.env`、不发起网络调用。

### 5. 运行静态检查与全量回归

```sh
uv run pyright
uv run pytest
```

预期：`pyright` 0 errors；恢复的 RAG 基线与新增 LLM/Agent 测试全部通过；全量离线测试在 60 秒内完成（SC-009）。

### 6. 真实执行路径与状态切换抽查

以下抽查建议通过对应测试或一次性 Python 探针（使用假模型，不调用真实服务）执行：

1. **提供方切换与拒绝（US1/US6）**：用 `LLM_PROVIDER=openai` + 假提供方替身完成一次 `chat`；将 `LLM_PROVIDER` 设为 `gemini`，确认 `create_llm` / 能力解析在触达外部服务前抛出 `LLMUnsupportedProviderError`，消息包含可用提供方 `openai` 与不支持原因、不含密钥；对仅声明部分能力的替身提供方请求未声明能力，确认抛 `LLMUnsupportedCapabilityError`。
2. **多轮会话与工具记录（US2）**：用同一 `AgentService` 与 `session_id` 连续运行两轮（真实 `create_agent` + 假模型）；确认第二轮历史包含第一轮消息与工具结果，另一 `session_id` 无串话；响应含有序 `tool_calls` 与 `usage`；配置 `response_model` 时 `structured_output` 为预期 Pydantic 实例；历史超过 `LLM_HISTORY_MAX_MESSAGES` 后检查 `session_store.load(session_id).messages` 长度受限且无孤立工具消息。
3. **副作用审批中断-恢复（US2/US3）**：用带只读与副作用声明的演示工具构造注册表；运行触发副作用工具，确认 `status="awaiting_approval"`、`pending_approvals` 含工具名/调用标识/参数摘要；携带 `ApprovalDecision(tool_call_id=..., decision="reject")` 恢复，确认工具未执行且记录为 `rejected` 并得到最终回复；再次运行并批准，确认工具执行次数恰为 1；对已完成会话重复恢复，确认抛 `LLMSessionError` 且工具不再次执行。
4. **工具安全边界（US3）**：注册抛含内部路径/密钥异常的工具与超时工具，确认 `ToolRegistry.invoke` 返回 `ToolResult(is_error=True)` 且 `error_category` 为 `tool`/`timeout`，输出与追踪中不含敏感文本；未声明副作用的工具不直接执行（进入审批）；显式只读工具可直接执行；策略拒绝工具直接调用抛 `LLMToolPermissionError`。
5. **流式与异步（US4）**：用支持增量块与异步方法的假模型运行 `stream_chat`/`stream_agent`，确认事件顺序为文本增量 / 工具开始 / 工具结果 / 完成（或审批暂停时为待审批事件），聚合结果与服务层一致；不支持流式的提供方替身在输出任何事件前抛 `LLMUnsupportedCapabilityError`；取消异步任务或关闭生成器后确认后续不再产生事件且追踪标记取消状态。
6. **可观测性（US5）**：在无 Langfuse 凭据环境运行全部能力，确认空操作降级；使用测试替身追踪/捕获记录确认成功、失败、等待审批、工具调用均产生包含操作类型、状态、错误类别/可重试、耗时与适用标识的记录；默认 `LLM_TRACE_CONTENT=false` 时记录不含消息正文，开启为 `true` 后密钥值被脱敏屏蔽。
7. **兼容与示例（US7）**：以 `ChatRequest(prompt="...", history=[...])` 调用既有 `chat`/`chat_structured`/`chat_with_tools`（只读工具）确认工作；确认 `maple = "maple.main:main"` 入口在假模型/无真实凭据场景下按预期快速失败或完成审批恢复演示（不新增真实网络调用）；核对 `docs/llm开发手册.md` 配置表、错误表、不支持能力表与实现一致。

### 7. 检查文档与规格维护规则

```sh
ls docs/README.md docs/llm开发手册.md docs/rag开发手册.md README.md
rg -n "^## Clarifications" specs -g "spec.md" || echo "OK: none"
rg -n "NEEDS CLARIFICATION" specs/01-agent-llm-capabilities -g "*.md" | grep -v "checklists/requirements.md" || echo "OK: none"
rg --files -g "*.full.md" || echo "OK: none"
```

预期：文档与 README 存在且包含能力表、配置项表（名称/默认值/必填/失败行为）、错误语义、能力边界、不支持能力表与验证命令；规格无残留 `Clarifications` 追加块或未决占位符；无 `.full.md`；`changes/INDEX.md` 中 CR 行与 CR 文件状态一致；实现任务与验证记录按规则写入 `history/README.md` 与 `history/tasks-YYYY-MM-DD.md` 并更新 `changes/` 中相应 CR。

## 验收判定

- 步骤 2、3、4、5 全部通过（离线、无 `.env`、静态检查无错误）。
- 步骤 6 的 7 组手工/测试抽查与规格用户故事 1–7 对应场景一致，无未解释偏差。
- 步骤 7 的文档与规格维护检查通过，且覆盖边界与已知限制在开发手册中如实说明。
