# Maple Agent Framework

基于 LangChain v1 + LangGraph + Langfuse 的 Agent 业务基座框架，当前提供 LLM/Agent 编排能力包（`src/llm`）与可插拔 RAG 检索能力包（`src/rag`），入口层为 `src/maple`。

## 能力列表

| 能力 | 入口 | 说明 |
| --- | --- | --- |
| 模型对话与结构化输出 | `llm.chat` / `achat` / `chat_structured` / `achat_structured` | 系统提示、历史、用量/结束原因、类型化错误与提供方能力校验 |
| 流式输出 | `llm.stream_chat` / `astream_chat` | 增量文本与完成事件；不支持流式提供方提前拒绝 |
| Agent 编排 | `llm.AgentService` | 基于 `create_agent`；多轮会话、结构化输出、工具记录、迭代上限、副作用工具审批中断-恢复、流式/异步 |
| 工具安全边界 | `llm.ToolRegistry` / `declare_tool` / `ToolPolicy` | 声明式副作用保护、策略与范围、超时、错误脱敏、结构化结果与追踪 |
| MCP 工具源 | `llm.McpToolProvider` / `load_mcp_settings` / `McpAdapter` | 从 MCP 服务端（stdio/http/sse）发现并转换工具；命名空间、副作用声明默认安全、结果归一化与追踪；可选依赖懒加载 |
| 提供方扩展 | `llm.ProviderRegistry` / `create_llm` / `run_provider_conformance` | 内置 OpenAI 可用，Gemini 为已知不受支持项；懒加载与一致性检查 |
| 追踪 | `llm.trace` / `build_callbacks` / `flush_tracing` | Langfuse v5，经统一抽象上报，无凭据自动降级 |
| RAG 检索 | `rag.RagService` | 存储无关契约、能力协商、零外部依赖 `memory` 参考后端与一致性检查 |

## 核心依赖基线

- Python >= 3.12（`.python-version` 固定 3.12）
- `langchain >= 1.7.0`、`langchain-core >= 1`、`langgraph >= 1.3.5`、`langchain-openai >= 1.8.11`
- `langfuse >= 5.3.0`、`pydantic >= 2.14.4`、`python-dotenv >= 1.2.4`
- 可选 MCP 工具源依赖：`uv sync --extra mcp` 安装 `langchain[mcp]`（FastMCP）；真实连接工厂/适配器在缺少 FastMCP 时懒加载并抛 `LLMMissingDependencyError`，不影响其他能力
- 开发依赖：`pytest >= 9.2.0`、`pyright >= 1.1.414`
- 依赖声明单源：`pyproject.toml` 与 `uv.lock`；统一使用 `uv sync` / `uv run` 工作流。

## 入口点

- 命令行入口：`maple = "maple:main"`，实现位于 `src/maple/main.py:main`，演示电商客服 Agent 的工具调用与副作用工具审批中断-恢复流程。
- 运行前需在环境变量或 `.env` 中配置 `LLM_MODEL`、`LLM_BASE_URL`、`LLM_API_KEY`（可选 `LLM_PROVIDER` 默认 `openai`）；Langfuse 凭据可选；使用 MCP 工具源时额外配置 `MCP_SERVERS` JSON（见开发手册 §6）。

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
