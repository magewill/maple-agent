# Implementation Plan: Agent 与 LLM 能力补齐与完善

**Branch**: `01-agent-llm-capabilities` | **Date**: 2026-12-20 | **Spec**: [spec.md](./spec.md)

**Note**: This file is filled in by the `/speckit.plan` command. Its definition describes the execution workflow.

## Summary

本功能在既有 `src/maple/llm/` 能力包内补齐 Agent 与 LLM 能力缺口：建立统一类型化错误契约与响应元数据；以可扩展提供方注册/工厂替代硬编码分支，将不可用的 Gemini 收敛为配置/模型创建阶段的明确拒绝与不支持能力声明；新增 `AgentService` 提供多轮有状态会话、结构化输出、工具调用记录与迭代上限；以中断-恢复审批与工具安全执行边界落实副作用保护与未声明工具的保守默认；提供对话/结构化/Agent 的同步、异步与流式事件契约；完善模型调用、Agent、工具与审批的统一追踪及敏感信息保护；恢复既有 RAG 离线测试基线，并补齐 LLM/Agent 离线测试与开发手册。

技术路径：基于已安装的 `langchain 1.7.0` / `langgraph 1.3.5`，继续以 `create_agent` 作为唯一 Agent 构造入口；使用 LangGraph 的 `HumanInTheLoopMiddleware` 实现中断-恢复审批，使用局部 `InMemorySaver` 承载单次运行的中断状态；使用项目自有 `SessionStore` 协议与进程内参考实现保存并按上限裁剪会话历史，每轮将裁剪后的历史与当前输入送入新建的 Agent 图，使会话状态有界且工具调用与结果配对完整；以 `ProviderAdapter` 协议 + `ProviderRegistry` + 懒加载适配器实现提供方扩展与能力声明，OpenAI 为内置可用提供方，Gemini 为已登记但不受支持项；以 `LLMError` 层次与提供方错误分类器统一错误类别、可重试标记与脱敏消息；以 Agent 中间件把工具调用接入 `ToolRegistry` 的统一超时、策略、脱敏与追踪核心；通过编译图 `stream(..., stream_mode=["updates", "messages"])` / `astream` 输出契约化的流式事件。不新增运行时依赖，不修改 `src/maple/rag/` 行为，不修改宪法正文。

## Technical Context

**Language/Version**: Python 3.12（`requires-python >= 3.12`，`.python-version` 固定 3.12）

**Primary Dependencies**: 不新增依赖，`pyproject.toml` 与 `uv.lock` 不改动。沿用 `langchain >= 1.7.0`（已装 1.7.0，`langchain.agents.create_agent` 唯一 Agent 入口）、`langchain-core >= 1`（已装 1.9.5，消息/工具/回调/流式抽象）、`langgraph >= 1.3.5`（已装 1.3.5，`InMemorySaver`、`interrupt`、`Command`）、`langchain-openai >= 1.8.11`（已装 1.8.11，`ChatOpenAI`）、`langfuse >= 5.3.0`（已装 5.3.0，经现有追踪抽象）、`pydantic >= 2.14.4`、`python-dotenv >= 1.2.4`。`langchain-gemini 0.1.1` 已安装但为空壳（`langchain_gemini/__init__.py` 0 字节），本次不引用、不新增其真实集成依赖，Gemini 作为已知不受支持提供方登记并快速拒绝。开发依赖沿用 `pytest >= 9.2.0`、`pyright >= 1.1.414`。

**Storage**: 新增项目自有 `SessionStore` 协议与零外部依赖、线程安全的进程内参考实现 `InMemorySessionStore`，按会话保存经 `langchain_core.messages.messages_to_dict` 序列化的消息列表与待审批元数据（`SessionState`），支持按上限裁剪并保持工具调用配对；单次 Agent 运行的审批中断由局部 `InMemorySaver` 承载，运行完成或恢复完成后释放，不将 checkpointer 作为跨轮会话存储。外部持久化会话存储（数据库/Redis 等）不在本次范围。

**Testing**: `uv run pytest` 离线单元测试 + `uv run pyright` 静态检查。先恢复既有 RAG 测试基线（`tests/conftest.py` 与 8 个 `tests/test_rag_*.py`，共 66 个用例），再新增 LLM/Agent 测试（假模型支持 `bind_tools`、同步/异步、流式、usage 元数据与结构化输出，工具/追踪使用测试替身）。全部测试隔离 `.env` 与凭据环境变量，不访问网络、真实模型、Langfuse 或外部数据库。

**Target Platform**: Python 3.12 跨平台（Windows / Linux / macOS），不依赖平台特性。

**Project Type**: 单项目 Python 库/CLI（`src/` 布局，入口 `maple = "maple.main:main"` 保持不变）。

**Performance Goals**: 全量离线测试（恢复的 RAG 基线 + 新增 LLM/Agent 测试）在 60 秒内完成（SC-009）；取消后 1 秒内停止后续输出与工具执行并释放资源（SC-007）；流式按增量事件交付且聚合结果与非流式一致；配置加载、能力校验与参数校验不引入额外网络 I/O。

**Constraints**: 不新增依赖；既有公开调用方式（`chat`、`chat_structured`、`chat_with_tools`）、既有导出符号与示例入口保持可运行与语义兼容；新增环境变量覆盖超时、默认迭代上限、历史保留上限、工具超时与追踪内容开关，缺失必填项快速失败并报变量名，错误/日志/追踪不出现密钥；Gemini 在配置加载或模型创建阶段明确拒绝并列出可用提供方，不新增集成依赖；副作用工具审批采用中断-恢复且不提供并行同步回调 API；未声明副作用的工具默认按潜在副作用处理；会话历史有界并保持当前轮输入及工具调用与结果配对；全部模型/Agent/工具/审批操作经既有追踪抽象上报，无凭据时退化空操作；`src/maple/rag` 行为与既有追踪函数签名保持兼容。

**Scale/Scope**: 修改 `src/maple/llm` 现有模块（`contracts.py`、`config.py`、`factory.py`、`client.py`、`agent.py`、`messages.py`、`tracing.py`、`tools/registry.py`、`tools/weather.py`、`tools/order.py`、`tools/after_sales.py`、`__init__.py`、`tools/__init__.py`），新增 `errors.py`、`provider.py`、`registry.py`、`conformance.py`、`session.py`、`providers/` 包与 `providers/{__init__,openai,gemini}.py`；更新 `src/maple/main.py` 演示审批恢复流程；新增 `tests/`（恢复 8 个 RAG 测试文件 + 约 12 个 LLM/Agent 测试文件）与 `docs/`（`README.md`、`llm开发手册.md`、`rag开发手册.md`），同步 `README.md`。不修改 `src/maple/rag/` 实现、`pyproject.toml` 依赖、`uv.lock` 与宪法正文。

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| 宪法条款 | Phase 0 前门禁判定 | Phase 1 设计后复核 |
|---|---|---|
| I. LangChain v1 Agent 标准 (NON-NEGOTIABLE) | PASS | 唯一 Agent 构造仍集中在 `src/maple/llm/agent.py` 且只调用 `langchain.agents.create_agent`，系统提示经 `system_prompt` 传入；模型提供方经 `langchain-openai` 接入，Gemini 不引入其他 SDK，配置/创建阶段明确拒绝并列出可用提供方；不引入 v0.x API 或手写工具循环。 |
| II. Pydantic v2 数据契约 | PASS | 请求/响应、Agent 结果、用量、工具声明/策略/结果/调用记录、审批请求/决定、提供方能力、流式事件、会话状态与一致性报告均为 Pydantic v2 冻结模型；工具输入/输出与配置沿用 Pydantic；跨模块以类型化契约传递，会话持久化消息使用 LangChain 官方 `messages_to_dict` 序列化负载而非临时字典。 |
| III. Langfuse v5 可观测性 | PASS | 全部模型/Agent/工具/审批操作经 `src/maple/llm/tracing.py` 的 `trace`/`build_callbacks`/`flush_tracing` 上报；无凭据/关闭时退化为空操作；保留 `flush_tracing`；内容级记录默认关闭（`LLM_TRACE_CONTENT=false`），开启时脱敏密钥，符合原则 XI。 |
| IV. 环境驱动配置与密钥卫生 | PASS | `src/maple/llm/config.py` 经 `python-dotenv` 加载环境变量；新增可选配置项具明确默认值与失败行为，新开关默认关闭；必填变量缺失快速失败并报变量名；凭据为 `SecretStr`，错误/测试/文档不含密钥；单测不依赖 `.env`。 |
| V. 分层架构边界 | PASS | 业务调用方只依赖公开函数/`AgentService` 与 `contracts.py`；提供方协议与注册表隔离模型构造；工具执行经 `ToolRegistry` 统一边界；追踪经 `tracing.py`；模型/工具可独立测试，不调用真实模型。 |
| VI. 单一职责与模块边界 | PASS | 配置、契约、错误、提供方协议/注册/适配、会话状态、消息处理、基础调用、Agent 编排、工具注册/执行、一致性检查、追踪各归属独立模块；`__init__.py` 仅聚合导出，无业务逻辑。 |
| VII. 领域导向模块组织 | PASS | 复用现有 `src/maple/llm` 分层：`errors.py`/`contracts.py`/`config.py`、`provider.py` 协议、`providers/` 适配器、`session.py` 会话状态、`agent.py` 编排、`tools/registry.py` 工具注册/执行；不新建多域 `tools.py`；不读取跨域私有状态；`src/maple/rag` 行为不变且仅复用 `maple.llm.tracing` 公开抽象。 |
| VIII. LangChain 生态基座框架 (NON-NEGOTIABLE) | PASS | 提供方可替换能力具备类型化契约、错误层次、配置加载、`ProviderAdapter` 协议、`ProviderRegistry` + `factory`、内置参考实现（OpenAI）、`conformance.py` 可复用一致性检查与开发手册；适配器懒加载、未启用依赖缺失映射为类型化错误；复用 LangChain/LangGraph 的 Agent、消息、工具、中间件、打桩能力，不重写协议栈；遵循 YAGNI 与单一机制（一种审批模型、一个工具执行核心、一个 Agent 入口）。 |
| IX. 稳定公开契约与演进 | PASS | 既有公开函数/导出/工具示例/错误消息语义按兼容方式演进：新增字段带默认值、保留 `chat`/`chat_structured`/`chat_with_tools` 调用方式，`chat_with_tools` 作为兼容包装委托 `AgentService`；D-1 错误类型收敛按不可重试/可重试类别与迁移说明在契约文档记录；契约变更同步记录到 `contracts/llm-capability-contract.md`。 |
| X. 统一错误与结果语义 | PASS | `src/maple/llm/errors.py` 定义 `LLMError` 基类、`LLMErrorCategory` 与 `retryable`，覆盖配置/依赖/认证/限流/超时/连接/服务端/内容策略/结构化输出/能力不支持/校验/工具/Agent 上限/取消/会话/追踪等失败类别；提供方 SDK 异常在适配器边界翻译并保留原因链；工具失败转为结构化 `ToolResult`/错误 `ToolMessage` 并脱敏；失败不以空结果伪装；工具输出/检索内容按不可信数据处理。 |
| XI. 运行时、上下文与安全纪律 | PASS | 会话存储/提供方注册表显式注入而非模块级可变状态；模型与工具调用具备显式超时，重试不引入自动重试（OpenAI 客户端 `max_retries=0`），Agent 循环受 `max_iterations` 约束，历史受保留上限约束；异步路径使用原生异步或 `to_thread`，取消与超时释放资源；追踪记录安全元数据；日志使用 `logging`，库模块不 `print`；不记录密钥/Raw PII/完整敏感文本。 |
| XII. 命名、文档与仓库稳定 (NON-NEGOTIABLE) | PASS | 命名遵循 `*Settings`/`*Request`/`*Response`/`*Result`/`*Record`/`*Info`/`*Capabilities`/`*Service`/`*Registry`/`*Error` 约定；不新增 `utils.py`/`helpers.py`；不新增顶层目录（恢复固定骨架中的 `tests/` 与 `docs/`）；交付 `docs/llm开发手册.md`、`docs/rag开发手册.md`、`docs/README.md` 并同步 `README.md` 能力/配置/入口章节；变更按 spec-layout 登记 CR 与 history。 |
| 技术栈与交付约束 | PASS | Python 3.12；不新增依赖；继续以 `uv` 为唯一依赖/构建工作流；`pyproject.toml` 与 `uv.lock` 不修改；入口 `maple = "maple.main:main"` 保持。 |
| Additional Constraints §1–§8 | PASS | 基线版本不变；依赖单源不变；无新依赖故无新依赖论证/许可证/CVE 变更；提供方能力如实声明且不支持项登记手册；工具输入 Pydantic 校验、副作用显式声明与最小权限；结论标明覆盖边界；第三方语义已通过本地最小探针验证并记录在 `research.md`（`create_agent` 参数、中间件、`response_format`、中断恢复、流式模式、消息序列化、异常传播与超时配置）。 |
| 开发工作流与质量门禁 | PASS | 全部新增核心逻辑配离线单测，覆盖工具/配置/契约/提供方/客户端/Agent/会话/流式/追踪；测试使用假模型与测试替身，不依赖网络/真实服务/`.env`；恢复既有 RAG 测试基线并在每次实现后全量重跑；对 Agent 循环、配置装配、工厂/注册表、追踪回调用真实执行路径（假模型 + 真实 `create_agent`）验证；执行 `uv run pyright` 与 `uv run pytest` 并记录结果。 |

**Gate Result**: PASS（Phase 0 前与 Phase 1 后一致），无未豁免的宪法违规或复杂度例外。

## Project Structure

### Documentation (this feature)

```text
specs/01-agent-llm-capabilities/
├── spec.md                              # 需求规格（/speckit.specify）
├── plan.md                              # 本文件（/speckit.plan）
├── research.md                          # Phase 0：技术决策、探针证据与备选方案
├── data-model.md                        # Phase 1：实体、字段、校验规则、状态与关系
├── quickstart.md                        # Phase 1：离线验证与验收步骤
├── contracts/
│   └── llm-capability-contract.md       # Phase 1：公开 API、提供方/错误/会话/工具/追踪契约
├── checklists/
│   └── requirements.md                  # 规格质量清单
├── changes/
│   ├── INDEX.md                         # 变更索引（已登记 CR-20261220-001）
│   └── CR-20261220-235010.md            # 澄清记录 CR
├── history/
│   └── README.md                        # 历史任务索引（实现完成后登记）
└── tasks.md                             # /speckit.tasks 输出（本命令不创建）
```

### Source Code (repository root)

```text
src/
├── llm/
│   ├── __init__.py                      # 扩展公开 API 聚合导出（仅重导出与 __all__）
│   ├── errors.py                        # 新增：LLMErrorCategory、LLMError 层次与安全消息构造
│   ├── contracts.py                     # 扩展：Chat/Agent/工具/审批/流式/提供方/一致性契约模型
│   ├── config.py                        # 扩展：LLMSettings 新配置项、严格校验与类型化快速失败
│   ├── provider.py                      # 新增：ProviderAdapter 协议与能力判定辅助
│   ├── registry.py                      # 新增：ProviderRegistry 注册、懒加载、能力查询与快速失败
│   ├── factory.py                       # 扩展：内置 openai/gemini 登记、create_llm 与能力查询
│   ├── providers/
│   │   ├── __init__.py                  # 仅聚合导出（不急切导入适配器实现）
│   │   ├── openai.py                    # OpenAI 适配器：ChatOpenAI 构造与 SDK 异常分类
│   │   └── gemini.py                    # Gemini 已知但不受支持的声明（不导入 langchain_gemini）
│   ├── conformance.py                   # 新增：提供方契约一致性检查与报告模型
│   ├── client.py                        # 扩展：同步/异步/流式对话与结构化输出、能力校验、错误映射
│   ├── agent.py                         # 扩展：AgentService、审批中断恢复、流式事件、兼容包装
│   ├── messages.py                      # 扩展：系统提示转换、用量/结束原因/工具记录提取、历史裁剪
│   ├── session.py                       # 新增：SessionStore 协议、SessionState 与 InMemorySessionStore
│   ├── tools/
│   │   ├── __init__.py                  # 仅聚合导出
│   │   ├── registry.py                  # 扩展：ToolDeclaration/ToolPolicy、超时、脱敏、策略、追踪、声明辅助
│   │   ├── weather.py                   # 标注只读副作用声明
│   │   ├── order.py                     # 标注只读副作用声明
│   │   └── after_sales.py               # 查询标注只读、售后申请标注副作用
│   └── tracing.py                       # 扩展：安全元数据、状态/错误标记、内容开关与脱敏、降级
├── maple/
│   └── main.py                          # 更新：AgentService 审批恢复演示，退出前刷新追踪
└── rag/                                 # 保持不变（行为与测试基线兼容）

tests/
├── conftest.py                          # 恢复并扩展：离线环境隔离 + 假模型/测试替身夹具
├── test_rag_config.py                   # 恢复自既有 RAG 基线（断言不变）
├── test_rag_contracts.py                # 恢复
├── test_rag_fusion.py                   # 恢复
├── test_rag_memory_backend.py           # 恢复
├── test_rag_negotiation.py              # 恢复
├── test_rag_registry.py                 # 恢复
├── test_rag_service.py                  # 恢复
├── test_rag_conformance.py              # 恢复
├── test_llm_config.py                   # 新增：配置项、默认值、快速失败与密钥卫生
├── test_llm_contracts.py                # 新增：契约校验、默认值兼容与流式事件模型
├── test_llm_providers.py                # 新增：注册表、能力声明、Gemini 拒绝、扩展与一致性检查
├── test_llm_client.py                   # 新增：对话/结构化/错误映射/能力拒绝/同步异步
├── test_llm_streaming.py                # 新增：流式对话与 Agent 事件、取消与清理
├── test_llm_messages.py                 # 新增：消息转换、用量/记录提取、会话历史裁剪配对
├── test_llm_agent.py                    # 新增：多轮会话、工具记录、结构化、迭代上限、隔离
├── test_llm_approval.py                 # 新增：副作用审批中断-恢复、拒绝、重复恢复与并发
├── test_llm_tools.py                    # 新增：声明/策略/超时/脱敏/参数校验/演示工具兼容
├── test_llm_tracing.py                  # 新增：追踪元数据、状态、内容策略、降级与鉴权失败
└── test_llm_compat.py                   # 新增：既有公开入口/示例流程兼容验证

docs/
├── README.md                            # 新增：文档索引
├── llm开发手册.md                        # 新增：公开能力、配置表、错误、边界、不支持表、验证
└── rag开发手册.md                        # 新增：同步收敛 D-3 的 RAG 能力手册（依据既有契约）

README.md                                # 更新：能力表、依赖、入口点、文档索引

pyproject.toml / uv.lock                 # 不修改（依赖不变）
```

**Structure Decision**: 采用单项目结构，继续扩展 `src/maple/llm/` 能力包，不引入平行栈或新顶层目录；恢复固定骨架中的 `tests/` 与 `docs/` 以收敛 D-3/D-4。`src/maple/llm/` 内遵循宪法第八条分层：`contracts.py`/`errors.py`/`config.py` → 协议（`provider.py`、`session.py` 中 `SessionStore`）→ 适配实现（`providers/`、`InMemorySessionStore`）→ 编排（`client.py`、`agent.py`、`tools/registry.py`）→ 注册与工厂接线（`registry.py`、`factory.py`）→ 一致性检查（`conformance.py`）与追踪（`tracing.py`）。`src/maple/rag/` 仅通过既有 `src/maple/llm/tracing.py` 公开函数依赖，不反向引用 LLM 新模块；工具示例保持域模块归属并补充副作用声明。测试基线恢复既有 RAG 契约测试（断言不改）并新增按能力模块组织的 LLM/Agent 离线测试，使用真实 `create_agent` + 假模型执行路径验证；文档交付 `docs/llm开发手册.md`、`docs/rag开发手册.md`、`docs/README.md` 与 `README.md` 同步。

## Complexity Tracking

无宪法违规或豁免项。

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| 无 | 不适用 | 不适用 |
