# Quickstart: 可插拔 RAG 检索后端统一接口

**Feature**: `002-rag-backend-interface` | **Date**: 2026-12-20

本指南用于在本地离线验证本次实现是否满足规格与契约。全部验证不需要真实数据库、模型服务、Langfuse 或本地 `.env`。

## 前置条件

- 位于仓库根目录（含 `src/maple/rag/`、`tests/`、`specs/002-rag-backend-interface/`）。
- 已安装 `uv`，且依赖已同步（本次不新增依赖；若环境未就绪执行 `uv sync`）。
- 无需网络、无需外部服务、无需 `.env` 文件。

## 验证步骤

### 1. 确认产物与新增模块结构

```sh
ls specs/002-rag-backend-interface/
ls specs/002-rag-backend-interface/contracts/
ls src/maple/rag/ src/maple/rag/backends/
```

预期存在：`spec.md`、`plan.md`、`research.md`、`data-model.md`、`quickstart.md`、`contracts/rag-backend-contract.md`、`checklists/requirements.md`、`changes/INDEX.md`、`history/README.md`；源码模块清单与 `plan.md` 中 `src/maple/rag/` 结构一致。

### 2. 运行 RAG 功能单元测试

```sh
uv run pytest tests/test_rag_*.py -q
```

预期：全部通过，涵盖：

- 配置：`RAG_BACKEND` 缺失/未知快速失败并报变量名，`RAG_EMBEDDING_DIMENSION` 校验（`test_rag_config.py`、`test_rag_registry.py`）。
- 契约与不变量：非法参数、模型冻结、排序/分数/结果一致性校验（`test_rag_contracts.py`）。
- 能力协商与融合：原生/融合降级/不支持、过滤能力校验、RRF 归一化与确定性排序（`test_rag_negotiation.py`、`test_rag_fusion.py`）。
- 服务编排：向量解析顺序（显式向量/嵌入器/服务端嵌入/缺失报错）、维度冲突、批量上限、部分失败报告、删除二选一、异常包装脱敏、追踪输入不含内容/密钥、无 Langfuse 时正常退化（`test_rag_service.py`）。
- 参考后端：集合生命周期与幂等删除、幂等写入、三种检索模式、四种过滤操作符、过滤删除、维度不匹配、集合不存在区分（`test_rag_memory_backend.py`）。

### 3. 运行契约一致性套件（SC-003、SC-004）

```sh
uv run pytest tests/test_rag_conformance.py -q
```

预期：`run_conformance` 在 `memory` 后端上全部检查项通过（含能力合法性、集合生命周期、缺失集合错误、空集合检索、幂等写入、模式与分数范围、元数据过滤、按 ID 删除、过滤删除、排序不变量），且不访问网络或真实服务。

如需确认套件可独立运行，可在测试中查看 `ConformanceReport` 字段：

```sh
uv run pytest tests/test_rag_conformance.py -q -k "conformance" -s
```

预期输出包含通过的检查计数，失败项列表为空；总耗时远低于 60 秒。

### 4. 验证离线与无 `.env` 约束

```sh
env -u LLM_API_KEY -u LANGFUSE_PUBLIC_KEY -u LANGFUSE_SECRET_KEY uv run pytest tests/test_rag_*.py -q
```

预期：全部通过；测试夹具已隔离 `dotenv` 与 RAG/LLM/Langfuse 环境变量，不读取本地 `.env`。

### 5. 运行静态检查与全量回归

```sh
uv run pyright
uv run pytest
```

预期：`pyright` 无错误；原有 LLM 测试与新增 RAG 测试全部通过，`src/maple/llm` 行为无变化。

### 6. 按规格场景人工抽核

对照 `spec.md` 的用户故事与验收标准逐项确认：

1. **US1**：用 `MemoryRagBackend` 经 `RagService` 完成 `ensure_collection` → `upsert` → `retrieve` → 同 ID 覆盖写 → `delete(ids=...)` → 再检索；确认结果含 `id/content/score/metadata`、覆盖不重复、删除不存在 ID 不报错、非法 `top_k`/`min_score` 返回校验错误。
2. **US2**：切换 `RagSettings` 中的后端标识或注入测试替身后端，确认调用代码不变；未配置/未知 `RAG_BACKEND` 时错误消息包含变量名或可用后端列表；缺失依赖映射为 `RagMissingDependencyError`。
3. **US3**：构造仅支持部分模式的替身后端，确认未支持模式在 `allow_degradation=False` 时报 `RagUnsupportedCapabilityError`；`hybrid` 在允许降级且支持 `vector`+`keyword` 时返回 `degraded=True` 与 `degradation_reason`；不支持过滤操作符始终报错。
4. **US4**：通过 `BackendRegistry.register` 注册新替身后端并经 `factory`/服务选中，确认调用方与契约无改动；存在未启用且依赖缺失的后端登记时，已启用后端仍能正常工作。

### 7. 检查文档规格维护规则

```sh
rg -n "^## Clarifications" specs/002-rag-backend-interface -g "*.md" || echo "OK: none"
rg -n "NEEDS CLARIFICATION" specs/002-rag-backend-interface -g "*.md" | grep -v "checklists/requirements.md" || echo "OK: none"
```

预期：规格与计划产物中无残留 `Clarifications` 追加块与未决占位符；`changes/INDEX.md` 与 `history/README.md` 保持索引结构（本次计划阶段不新增 CR 与历史任务）。

## 验收判定

满足以下全部条件即通过：

1. `uv run pytest tests/test_rag_*.py` 与 `uv run pyright` 通过，`uv run pytest` 全量无回归。
2. 参考后端与契约一致性套件均离线通过，无网络/外部服务/`.env` 依赖。
3. 错误/日志/追踪中无密钥值，追踪输入输出不含文档内容、查询原文或向量。
4. 调用方仅依赖 `RagService` 与公共契约；新增后端无需修改服务、契约、协商、融合或调用方代码。
