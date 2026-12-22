# Implementation Plan: 可插拔 RAG 检索后端统一接口

**Branch**: `002-rag-backend-interface` | **Date**: 2026-12-20 | **Spec**: [spec.md](./spec.md)

**Note**: This file is filled in by the `/speckit.plan` command. Its definition describes the execution workflow.

## Summary

本功能在 `src/maple/rag/` 新增独立检索域包，提供与数据库实现无关的 RAG 后端契约：集合生命周期、文档分块幂等写入、删除、向量/关键词/混合检索、元数据过滤、能力声明与协商、按环境变量选择后端、类型化错误、追踪接入，以及零外部依赖的进程内参考后端和可复用契约一致性检查套件。

技术路径：以 Pydantic v2 冻结模型定义全部外部数据契约与能力模型；以 `RagBackend` 协议约束适配器，由 `RagService` 统一编排参数校验、向量解析、能力协商、混合检索降级融合与追踪；以 `BackendRegistry` + 懒加载工厂解决后端注册与可选依赖隔离；以 `maple.llm.tracing.trace` 作为唯一追踪抽象；本次不新增运行时依赖，不修改 `src/maple/llm` 现有行为（仅统一 `maple` 命名空间导入），具体数据库适配器留待后续按需实现。

## Technical Context

**Language/Version**: Python 3.12（`requires-python >= 3.12`）

**Primary Dependencies**: 不新增依赖。使用现有 `pydantic >= 2.14.4`（数据契约与配置模型）、`python-dotenv >= 1.2.4`（环境加载）、`langfuse` 现有追踪链路（经 `src/maple/llm/tracing.py` 封装）；参考后端仅使用标准库。开发依赖沿用已有 `pytest >= 9.2.0`、`pyright >= 1.1.414`，均已在 `pyproject.toml` 的 dev 依赖组中声明。

**Storage**: 进程内参考后端（`src/maple/rag/backends/memory.py`），无外部存储、无持久化；后续数据库适配器按契约实现并由配置选择。

**Testing**: `pytest` 单元测试 + `pyright` 静态检查；全部测试离线、无真实数据库/模型/Langfuse 调用，使用测试替身与进程内参考后端。

**Target Platform**: Python 3.12 跨平台（Windows / Linux / macOS），不依赖平台特性。

**Project Type**: 单项目 Python 库/CLI（`src/` 布局，入口 `maple = "maple.main:main"` 保持不变）。

**Performance Goals**: 参考后端契约一致性套件在 60 秒内完成（SC-004）；参考后端单次检索在 10,000 分块规模下目标 1 秒内返回（非硬性门禁）；`RagService` 自身仅做校验、协商与轻量融合，不引入额外网络或 I/O。

**Constraints**: 接口为同步契约（初版不提供 async 变体）；所有公开数据契约使用 Pydantic v2 冻结模型；后端选择与连接配置走环境变量，缺失必填变量快速失败并报出变量名；错误/日志/追踪不得泄露密钥、完整文档内容或向量；能力不足不得静默降级；未启用后端缺少可选依赖不得影响其他后端；不新增依赖、不修改 `src/maple/llm` 现有实现；单测不依赖 `.env` 或网络。

**Scale/Scope**: 新增 `src/maple/rag/` 一个领域包（约 13 个模块）；新增 7 个测试文件并更新 `tests/conftest.py` 的环境隔离；内置仅 1 个参考后端（`memory`），不包含 Chroma、Qdrant、Milvus、Weaviate、ParadeDB、Elasticsearch、RedisVL 等具体适配器。

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| 宪法条款 | Phase 0 前门禁判定 | Phase 1 设计后复核 |
|---|---|---|
| I. LangChain v1 Agent 标准 (NON-NEGOTIABLE) | PASS（N/A） | 不创建或修改 Agent，不调用 `create_agent`；不新增模型调用与提供方逻辑。 |
| II. Pydantic v2 数据契约 | PASS | `contracts.py` 中全部实体、枚举、能力声明、配置与返回模型均为 Pydantic v2 `BaseModel`（冻结、显式类型与描述）；跨模块传递不使用裸字典/元组。 |
| III. Langfuse v5 可观测性 | PASS | 所有 RAG 操作经 `src/maple/rag/service.py` 使用既有 `maple.llm.tracing.trace` 上报；不直接调用 Langfuse SDK；未配置凭据自动退化为空操作；追踪输入输出默认不含文档内容、向量与密钥。 |
| IV. 环境驱动配置与密钥卫生 | PASS | `rag/config.py` 通过 `dotenv` 加载环境变量；`RAG_BACKEND` 缺失/非法时抛出 `RagConfigurationError` 并报出变量名；测试不依赖本地 `.env`；错误信息仅包含变量名或后端标识，不包含值。 |
| V. 分层架构边界 | PASS | 调用方仅依赖 `RagService` 与 `src/maple/rag/contracts.py`；`RagService` 仅依赖 `RagBackend` / `Embedder` 协议、能力协商、融合模块与追踪抽象；参考后端仅依赖契约与错误类型，可独立测试。 |
| VI. 单一职责与模块边界 | PASS | 配置、契约、错误、协议、注册表、工厂、协商、融合、服务编排、参考后端与一致性套件分别独立成模块；`__init__.py` 仅聚合导出。 |
| VII. 领域导向模块组织 | PASS | 新增独立检索域 `src/maple/rag/`，不把存储后端契约塞入 `src/maple/llm` 或复用多域工具文件；仅复用 `maple.llm.tracing.trace` 共享抽象，不读取其他域私有状态。 |
| 技术栈与交付约束 | PASS | Python 3.12；不新增依赖；继续以 `uv` 为唯一依赖/构建工作流；`pyproject.toml` 与 `uv.lock` 无需改动。 |
| 开发工作流与质量门禁 | PASS | 全部核心逻辑（配置、契约校验、注册/工厂、协商、融合、服务、参考后端、一致性套件）配离线单测；产物须通过 `pyright` 与 `pytest`。 |

**Gate Result**: PASS（Phase 0 前与 Phase 1 后一致），无未豁免的宪法违规。

## Project Structure

### Documentation (this feature)

```text
specs/002-rag-backend-interface/
├── spec.md                              # 需求规格（/speckit.specify）
├── plan.md                              # 本文件（/speckit.plan）
├── research.md                          # Phase 0：设计决策与备选方案
├── data-model.md                        # Phase 1：实体、字段、校验规则与关系
├── quickstart.md                        # Phase 1：离线验证与验收步骤
├── contracts/
│   └── rag-backend-contract.md          # Phase 1：公共接口、后端协议、错误、配置与扩展契约
├── checklists/
│   └── requirements.md                  # 规格质量清单
├── changes/
│   └── INDEX.md                         # 变更索引（当前无 CR）
├── history/
│   └── README.md                        # 历史任务索引（当前无记录）
└── tasks.md                             # /speckit.tasks 输出（本命令不创建）
```

### Source Code (repository root)

```text
src/
├── llm/                                 # 保持不变；仅复用 tracing.trace 等共享抽象
│   └── tracing.py                       # 既有追踪抽象（被 rag/service.py 引用）
├── rag/                                 # 新增：可插拔 RAG 检索域
│   ├── __init__.py                      # 公开 API 聚合导出（无业务逻辑）
│   ├── config.py                        # RagSettings、RAG_BACKEND/RAG_EMBEDDING_DIMENSION 加载与 require_env
│   ├── contracts.py                     # Pydantic v2 冻结契约：枚举、能力、请求/结果、报告、集合信息
│   ├── errors.py                        # RagError 及类型化子类（含 ErrorCategory 映射、retryable）
│   ├── embedding.py                     # Embedder 协议（向量来源与存储解耦边界）
│   ├── backend.py                       # RagBackend 协议（集合/写入/删除/检索的统一契约）
│   ├── negotiation.py                   # 能力协商：检索模式计划（原生/融合降级/不支持）与过滤/删除校验
│   ├── fusion.py                        # 混合检索融合：RRF、归一化分数、确定性排序与 top_k/阈值
│   ├── registry.py                      # BackendRegistry：标识注册、懒加载查询与可用列表
│   ├── factory.py                       # 组合根：内置后端懒注册、create_backend 与依赖缺失映射
│   ├── service.py                       # RagService：输入校验、向量解析、后端编排、异常封装与追踪
│   ├── conformance.py                   # 框架无关的契约一致性检查套件与报告模型
│   └── backends/
│       ├── __init__.py                  # 仅聚合导出参考后端
│       └── memory.py                    # 零外部依赖进程内参考后端
└── test/                                # 保持不变（入口不接入 RAG）

tests/
├── conftest.py                          # 更新：追加 RAG 环境变量与 load_env 隔离
├── test_rag_config.py                   # 配置加载与快速失败
├── test_rag_contracts.py                # 契约校验与不变量
├── test_rag_registry.py                 # 注册表、懒加载、依赖缺失、工厂选择
├── test_rag_negotiation.py              # 模式能力协商与过滤/删除能力校验
├── test_rag_fusion.py                   # RRF 融合、归一化、确定性排序与阈值
├── test_rag_memory_backend.py           # 参考后端集合/幂等写入/检索/过滤/维度
├── test_rag_service.py                  # 编排、嵌入解析、降级、错误封装、追踪与脱敏
└── test_rag_conformance.py              # 一致性套件在参考后端上通过且离线

pyproject.toml                           # 不修改
uv.lock                                  # 不修改
```

**Structure Decision**: 采用单项目结构，新增顶层领域包 `src/maple/rag/`，与 `src/maple/llm/` 并列。检索存储契约与 LLM/Agent 编排职责不同，独立成域符合原则 VI/VII，也避免把多数据库适配逻辑塞入现有工具或模型工厂。跨域仅通过共享追踪抽象 `maple.llm.tracing.trace` 依赖，方向为 `rag -> 共享抽象`，不反向依赖。`src/maple/llm` 行为与 `src/maple/main.py` 入口流程保持兼容，保证既有行为零回归。

## Complexity Tracking

无宪法违规或豁免项。

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| 无 | 不适用 | 不适用 |
