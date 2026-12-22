# Maple Agent Framework

基于 LangChain v1 + LangGraph + Langfuse 的 Agent 业务基座框架，当前提供 LLM/Agent 编排能力包（`src/maple/llm`）与可插拔 RAG 检索能力包（`src/maple/rag`），统一位于 `maple` 顶层命名空间（`src/maple`）下；框架不内置业务演示代码或 CLI 入口。

## 能力列表

| 能力 | 入口 | 说明 |
| --- | --- | --- |
| 模型对话与结构化输出 | `maple.llm.client.LLMClient`（`chat`/`achat`/`chat_structured`/`achat_structured`）；兼容入口 `maple.llm.chat` 等 | 系统提示、历史、用量/结束原因、类型化错误与提供方能力校验 |
| 流式输出 | `maple.llm.stream_chat` / `astream_chat` | 增量文本与完成事件；不支持流式提供方提前拒绝 |
| Agent 编排 | `maple.llm.AgentService` | 基于 `create_agent`；多轮会话、结构化输出、工具记录、迭代上限、副作用工具审批中断-恢复、流式/异步、统一审批决定 `decide`/`adecide` |
| 工具安全边界 | `maple.llm.ToolRegistry` / `declare_tool` / `ToolPolicy` | 声明式副作用保护、策略与范围、超时、错误脱敏、结构化结果与追踪 |
| MCP 工具源 | `maple.llm.McpToolProvider` / `load_mcp_settings` / `McpAdapter` | 从 MCP 服务端（stdio/http/sse）发现并转换工具；命名空间、副作用声明默认安全、结果归一化与追踪；可选依赖懒加载 |
| 提供方扩展 | `maple.llm.ProviderRegistry` / `create_llm` / `run_provider_conformance` | 内置 OpenAI 可用，Gemini 为已知不受支持项；懒加载与一致性检查 |
| 追踪 | `maple.llm.trace` / `build_callbacks` / `flush_tracing` / `tracing_override` | Langfuse v5，经统一抽象上报，无凭据自动降级；支持服务级 `enable_tracing` 与回调去重 |
| 测试替身 | `maple.llm.testing`（`ScriptedChatModel` / `StructuredScriptedModel` / `AlwaysToolCallChatModel`、`make_ai_message`、`make_tool_call_message` 等） | 离线编写模型、工具调用、结构化输出与审批/迭代边界测试；不进入 facade |
| Agent 验证器 | `maple.llm.agent_conformance`（`AgentConformanceRunner` / `run_agent_conformance`）与 `maple.llm.verification`（`CheckSuite` / `run_check_suite`） | 框架通用模型调用、工具、审批、流式、会话、迭代、配置卫生与追踪自检；支持 `offline`/`live` 分组与名称筛选、结构化失败诊断与进度回调；仅返回结构化报告 |
| RAG 检索 | `maple.rag.RagService` | 存储无关契约、能力协商、零外部依赖 `memory` 参考后端与一致性检查 |

## 核心依赖基线

- Python >= 3.12（`.python-version` 固定 3.12）
- `langchain >= 1.7.0`、`langchain-core >= 1`、`langgraph >= 1.3.5`、`langchain-openai >= 1.8.11`
- `langfuse >= 5.3.0`、`pydantic >= 2.14.4`、`python-dotenv >= 1.2.4`
- 可选 MCP 工具源依赖：`uv sync --extra mcp` 安装 `langchain[mcp]`（FastMCP）；真实连接工厂/适配器在缺少 FastMCP 时懒加载并抛 `LLMMissingDependencyError`，不影响其他能力
- 开发依赖：`pytest >= 9.2.0`、`pyright >= 1.1.414`
- 依赖声明单源：`pyproject.toml` 与 `uv.lock`；统一使用 `uv sync` / `uv run` 工作流。

## 作为依赖导入

项目以 `maple-agent` 分发名打包（wheel 文件名 `maple_agent-<version>-...whl`），导入命名空间仍为 `maple`，内部包含 `maple.llm`（模型/Agent/工具/追踪）与 `maple.rag`（RAG 检索）；框架不内置业务工具或 CLI 入口。

```sh
uv build --wheel                                      # 产物位于 dist/
uv pip install dist/maple_agent-0.7.0-py3-none-any.whl  # 在目标环境安装
```

```python
from maple.llm import AgentService, chat, load_settings
from maple.rag import RagService
```

- **包布局与 facade**：`maple.llm.__init__`（20 个主入口）与 `maple.rag.__init__`（12 个主入口）只做精简 facade；契约、错误、配置辅助函数、提供方、MCP 与具体工具/后端实现从所属子模块导入（例如 `from maple.llm.contracts import ChatRequest`、`from maple.llm.errors import LLMError`、`from maple.rag.errors import RagError`、`from maple.rag.backends.memory import MemoryRagBackend`）。
- **OOP 调用服务**：`from maple.llm.client import LLMClient`；构造时注入默认 `llm`/`callbacks`/`settings`/`registry`/`capabilities`/`enable_tracing`，调用 `chat`/`achat`/`chat_structured`/`achat_structured`/`stream_chat`/`astream_chat` 方法，单次参数覆盖实例默认值；模块级同名函数保留为兼容委托入口。`LLMClient` 与 `AgentService` 均支持 `with` / `async with` 上下文管理，退出时自动 `close()` 刷新追踪（异步退出在工作线程执行、`enable_tracing=False` 跳过、已有异常时关闭失败不覆盖原异常）。
- **其他 OOP 服务**：`maple.llm.config.LLMConfig`、`maple.llm.factory.ProviderFactory`、`maple.llm.tracing.TracingService`、`maple.llm.conformance.ProviderConformanceRunner`、`maple.llm.agent_conformance.AgentConformanceRunner`、`maple.llm.verification.CheckSuite`、`maple.rag.config.RagConfig`、`maple.rag.factory.RagFactory`、`maple.rag.negotiation.CapabilityNegotiator`、`maple.rag.fusion.ReciprocalRankFusion`、`maple.rag.conformance.RagConformanceRunner`；对应模块级 `load_*`/`create_*`/`trace`/`run_*`/`resolve_*` 函数保留为兼容委托入口。
- **测试替身与验证器**：`from maple.llm.testing import ScriptedChatModel, StructuredScriptedModel, AlwaysToolCallChatModel, make_ai_message, make_tool_call_message, make_tool_calls_message, SlowSyncTool, FailingToolError` 用于离线测试；`from maple.llm.agent_conformance import AgentConformanceRunner, run_agent_conformance` 执行框架通用 Agent 能力自检并返回 `AgentConformanceReport`（不打印、不退出进程）；`from maple.llm.verification import CheckSuite, run_check_suite, CheckResult, VerificationReport` 执行业务自定义检查列表并复用同一报告模型与诊断字段（`CheckSuite` 构造校验非法项，检查仅接受 `str | None` 返回值）。以上均属子模块，不增加 `maple.llm.__all__`。
- **OOP 优先**：新代码优先使用类封装服务、适配器、注册表与存储并通过构造注入协作对象；既有函数式公开入口（`chat`、`load_settings` 等）保持不变。
- **无业务内置**：框架不提供演示业务工具、示例提示词或控制台命令；业务项目自行定义 LangChain 工具并通过 `declare_tool`/`AgentService`/`ToolRegistry` 注入。
- 可选 MCP 依赖通过 `mcp` extra 提供：`uv sync --extra mcp`（源码工作流）；下游安装 `maple-agent[mcp]` 时包含 `langchain[mcp]`。
- `.env` 定位：源码/可编辑安装优先加载仓库根 `.env`；安装 wheel 后 `load_env()` 从当前工作目录向上查找最近的 `.env`，未找到则不加载，也可直接使用进程环境变量或显式传入设置对象。运行前在环境变量或 `.env` 配置 `LLM_MODEL`、`LLM_BASE_URL`、`LLM_API_KEY`（可选 `LLM_PROVIDER` 默认 `openai`）；Langfuse 凭据可选；使用 MCP 工具源时额外配置 `MCP_SERVERS` JSON（见开发手册 §6）。
- `maple`、`maple.llm`、`maple.rag` 包均包含 `py.typed` 标记，支持下游 pyright/mypy 类型解析。

### 从 0.1.x 迁移到 0.2.0

0.2.0 为破坏性命名空间迁移：顶层 `llm` / `rag` 包移除，统一并入 `maple` 命名空间，并收敛包级 facade 导出。常见对照：

| 旧导入（0.1.x） | 新导入（0.2.0） |
| --- | --- |
| `from llm import AgentService, chat, load_settings` | `from maple.llm import AgentService, chat, load_settings` |
| `from llm import ChatRequest, ChatMessage` | `from maple.llm.contracts import ChatRequest, ChatMessage` |
| `from llm import LLMError, LLMConfigurationError` | `from maple.llm.errors import LLMError, LLMConfigurationError` |
| `from llm import McpToolProvider, load_mcp_settings` | `from maple.llm.mcp import McpToolProvider, load_mcp_settings` |
| `from llm import get_model, create_builtin_provider_registry, run_provider_conformance` | `from maple.llm.config import get_model`、`from maple.llm.factory import create_builtin_provider_registry`、`from maple.llm.conformance import run_provider_conformance` |
| `from rag import RagService` | `from maple.rag import RagService` |
| `from rag.errors import RagError` | `from maple.rag.errors import RagError` |

### 从 0.2.x 迁移到 0.3.0

0.3.0 移除框架内置的演示入口与示例业务工具，保持基座框架纯净：

- 删除 `maple.main`（`src/maple/main.py`）与 `pyproject.toml` 中的 `[project.scripts]`，不再安装 `maple` 控制台命令。
- 删除示例业务工具 `maple.llm.tools.weather`、`maple.llm.tools.order`、`maple.llm.tools.after_sales`。
- 业务项目自行定义工具并使用 `from langchain_core.tools import tool`、`maple.llm.declare_tool`、`AgentService` 与 `ToolRegistry` 组装；核心契约、审批与追踪机制不变。

### 从 0.3.x 迁移到 0.4.0

- 分发名 `maple` 更名为 `maple-agent`，避免与已有 PyPI 包名冲突；wheel 文件名变为 `maple_agent-0.4.0-py3-none-any.whl`。
- 导入命名空间保持 `maple` 不变（`from maple.llm import ...`、`from maple.rag import ...` 无需修改）。
- 依赖声明同步改为 `maple-agent` / `maple-agent[mcp]`；需先卸载旧分布 `pip uninstall maple` 再安装 `maple-agent`（或使用构建出的 wheel）。

### 从 0.4.x 迁移到 0.5.0

- 新增 OOP 服务类 `maple.llm.client.LLMClient`，封装模型解析、错误映射、结构化输出与追踪；模块级 `chat`/`achat`/`chat_structured`/`achat_structured`/`stream_chat`/`astream_chat` 保留为兼容委托入口，签名与行为不变，无需迁移代码。

### 从 0.5.x 迁移到 0.6.0

- 将配置、工厂、追踪、一致性检查、能力协商与检索融合重构为 OOP 服务类：`LLMConfig`、`ProviderFactory`、`TracingService`、`ProviderConformanceRunner`、`RagConfig`、`RagFactory`、`CapabilityNegotiator`、`ReciprocalRankFusion`、`RagConformanceRunner`。
- 既有模块级函数保留为兼容委托入口，签名与行为不变，无需迁移调用代码。

### 从 0.6.x 迁移到 0.7.0

0.7.0 为向后兼容的 MINOR 版本，不新增运行时依赖、`maple.llm.__all__` 仍为 20 项，既有签名与错误语义保持不变：

- **测试替身入库**：新增 `maple.llm.testing` 子模块，提供 `ScriptedChatModel`、`StructuredScriptedModel`、`AlwaysToolCallChatModel`、`make_ai_message`、`SlowSyncTool`、`FailingToolError`；原仅用于仓库测试的 `tests/llm_fakes.py` 已删除并统一迁移到包内导入。
- **审批便捷 API**：`ApprovalDecision.for_pending(...)` 与 `AgentService.decide(...)` / `adecide(...)` 可对响应中的全部待审批项统一批准或拒绝；内部仍委托既有 `resume`/`aresume`，保持并发锁、审批校验与幂等保护；`resume`/`aresume` 签名不变。
- **细粒度追踪开关与回调去重**：新增 `maple.llm.tracing.tracing_override`；`LLMClient`、`AgentService`、`chat_with_tools` 新增 `enable_tracing: bool | None = None`（`False` 关闭该实例 span 与 Langfuse 回调，`None`/`True` 按环境开关）。`build_callbacks` 在已包含 Langfuse 回调时不再重复追加；应用层只需传入业务自定义回调，不要手动传入 `build_callbacks()`。流式生成器逐迭代维护覆盖，不会向调用方上下文泄漏。
- **Agent 能力验证器与通用验证框架**：
  - 新增 `maple.llm.verification`：`CheckResult`（兼容 `AgentConformanceCheckResult`，新增 `duration_ms`、`error_type`、`error_category`、`retryable`）、`VerificationReport`（兼容 `AgentConformanceReport`，提供 `passed_count`、`failed_count`、`failures()`）、`CheckSuite` 与 `run_check_suite(checks, *, progress=None)`，统一负责计时、单项异常隔离、结果收集与进度回调；检查项非法输入与返回值类型不合法抛 `LLMValidationError`，进度回调异常仅记录警告。
  - `AgentConformanceRunner`/`run_agent_conformance` 支持 `include`/`exclude`/`groups`（`offline`/`live`）筛选与 `progress` 回调；非法筛选参数/未知检查项抛 `LLMValidationError`；新增 `config_and_secret_hygiene` 离线检查（分发包版本可读、配置字段与 api_key repr/str 脱敏、缺失必填配置抛出 `LLMConfigurationError`；存在部分/损坏的 `.env` 或环境配置时失败，仅无任何配置源时显式跳过）。模型类检查失败时报告包含异常类型名、错误类别与可重试标记，解析失败保留原始异常诊断。
- **服务生命周期**：`AgentService` 与 `LLMClient` 支持 `with` / `async with` 上下文管理，退出时自动调用 `close()` 刷新追踪（异步退出在工作线程执行，`enable_tracing=False` 跳过，已有业务异常时关闭失败不覆盖原异常）；同时提供显式 `close()`。
- **测试替身构造器**：`maple.llm.testing` 新增 `make_tool_call_message` 与 `make_tool_calls_message`，简化审批、多工具调用与迭代上限离线测试的消息构造；非法参数与空调用列表抛 `LLMValidationError`。

## 文档

- 文档索引：[docs/README.md](./docs/README.md)
- LLM 与 Agent 开发手册：[docs/llm开发手册.md](./docs/llm开发手册.md)
- RAG 检索开发手册：[docs/rag开发手册.md](./docs/rag开发手册.md)
- 规格与设计：`specs/01-agent-llm-capabilities/`、`specs/00-rag-backend/`

## 验证

```sh
uv run pytest -q
uv run --extra mcp pytest tests/test_llm_mcp.py -q   # 含真实 FastMCP 集成用例
uv run pyright
```
