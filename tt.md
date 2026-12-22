## 建议沉淀到基座的功能

### P0：通用验证检查执行框架

**现状**：`src/wms/verify.py` 中仍有一套与 WMS 业务无关的基础设施：

- `CheckResult`：检查名称、通过状态、详情、耗时
- `VerificationReport`：汇总 `ok`、`passed_count`
- `run_verification`：逐个执行、计时、单项异常隔离、收集结果
- `_expect_raises`：断言辅助

这部分任何业务项目接入通用验证器后都需要重复实现。

**建议沉淀位置**：`maple.llm.agent_conformance` 或新增子模块 `maple.llm.verification`

**建议 API**：

- `CheckResult`（可给现有 `AgentConformanceCheckResult` 增加可选 `duration_ms`，保持兼容）
- `VerificationReport`（统一 `passed`、`failed_names`、`passed_count`、失败详情汇总）
- `CheckSuite` 或 `run_check_suite(checks, *, progress=None)`：
  - 接收 `name -> callable` 检查列表
  - 负责计时、异常隔离、结果收集
  - 通过回调报告进度，库模块不打印、不退出进程
- `run_agent_conformance` 可作为内置检查集接入同一套报告模型

这样 `wms verify` 只需保留 WMS 业务断言列表，通用执行骨架由基座提供。

### P0：`AgentConformanceRunner` 检查筛选与诊断增强

**现状**：`wms verify` 每次都执行全部 20 项通用检查，其中约 12 项会调用真实模型，耗时长且容易触发网关限流。另外，模型类检查失败时报告消息只有“模型调用失败 / Agent 调用失败”，缺少错误类别与可重试标记。

**建议基座增强**：

1. 为每个检查项加元数据标签：`offline` / `live`，或支持检查名称列表。
2. `AgentConformanceRunner` 增加筛选参数，例如：
   - `include: Sequence[str] | None`
   - `exclude: Sequence[str] | None`
   - `groups: Sequence[Literal["offline", "live"]] | None`
3. 允许业务 CI 在无网关环境下只跑确定性检查，有网关时再跑完整集。
4. 报告失败信息补充结构化诊断：
   - 异常类型名
   - `LLMError.category`
   - `LLMError.retryable`
   - 失败详情汇总 helper，例如 `report.failures()`

### P1：配置与密钥卫生检查

**现状**：`src/wms/verify.py:check_settings()` 验证 `maple-agent` 版本、`load_settings()` 必填字段以及 API Key 不出现在 `repr` 中。这部分与 WMS 业务无关。

**建议**：作为内置 conformance 检查项（例如 `config_and_secret_hygiene`）加入基座验证器：

- `maple-agent` 分发包已安装且版本可读取
- `provider`、`model`、`base_url` 有效
- `api_key` 在配置 `repr` 中脱敏
- 必填配置缺失时抛出类型化 `LLMConfigurationError`

业务侧只保留业务配置检查（如 WMS 特有参数）。

### P1：Agent 服务生命周期与追踪刷新封装

**现状**：`WmsAgent.close()` 与 CLI 的 `try/finally` 都在重复调用 `flush_tracing()`，基座文档要求短生命周期进程退出前刷新追踪，但没有统一的便捷生命周期入口。

**建议**：为 OOP 服务提供上下文管理支持，例如：

```python
with AgentService(...) as service:
    ...
# 退出时自动 flush_tracing()
```

或提供通用的 `close()` / `flush_tracing` 约定。业务封装层不再重复实现关闭逻辑。

### P2：测试替身补充工具调用消息构造器

**现状**：`maple.llm.testing.ScriptedChatModel` 已可用，但编写业务侧“工具调用 → 审批 → 恢复”离线测试时仍需手写带 `tool_calls` 的 `make_ai_message` 结构。

**建议**：在 `maple.llm.testing` 增加便捷构造器，例如：

```python
make_tool_call_message(name, args, call_id, ...)
make_tool_calls_message([...], ...)
```

降低业务侧离线验证审批、多工具调用、迭代上限的样板代码。

## 不建议沉淀到基座的部分

以下内容应继续保留在 `wms`：

- `WmsStore`、库存/订单业务规则、`WmsError`
- WMS 业务工具 `build_wms_tools`、`wms:read` / `wms:write` scope 与系统提示词
- `InventoryAssessment` 业务结构化模型
- `WmsAgent` 这一业务装配入口（当前只是组合 store、工具、prompt 与 `AgentService`，无需再抽一层通用 Runtime）
- `WmsError` 转 JSON 业务错误结果的约定（属于业务错误策略，且基座工具错误语义需要保持统一脱敏与不可信数据处理）
- CLI 子命令、输出格式、`--approval` 默认拒绝策略

## 建议落地顺序

1. 通用 `CheckSuite` / 检查报告模型 + `wms verify` 改为调用该执行器
2. `AgentConformanceRunner` 检查分组/筛选与错误诊断增强
3. 配置与密钥卫生检查进入内置 conformance
4. `AgentService` 上下文管理刷新追踪
5. `maple.llm.testing` 工具调用消息构造器（按需）
