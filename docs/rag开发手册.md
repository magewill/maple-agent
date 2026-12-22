# RAG 检索开发手册

本手册说明 `src/maple/rag/` 能力包的公开用法、配置项、能力边界与验证方式。完整规格与契约见 `specs/00-rag-backend/spec.md` 与 `specs/00-rag-backend/contracts/rag-backend-contract.md`。

包布局：`maple.rag` 的 `__init__.py` 只维护 12 个主入口的精简 facade；错误、契约细节、一致性检查与具体后端实现从所属子模块导入（如 `maple.rag.errors`、`maple.rag.conformance`、`maple.rag.backends.memory`）。新代码优先采用 OOP 设计（服务、后端、注册表与存储以类封装并通过构造注入协作对象）；既有函数式公开契约保持不变。

OOP 服务：`maple.rag.config.RagConfig`、`maple.rag.factory.RagFactory`、`maple.rag.negotiation.CapabilityNegotiator`、`maple.rag.fusion.ReciprocalRankFusion`、`maple.rag.conformance.RagConformanceRunner`；对应模块级 `load_*`/`create_*`/`resolve_*`/`ensure_*`/`reciprocal_rank_fusion`/`run_conformance` 函数保留为兼容委托入口。

## 1. 能力总览

- 统一存储无关的检索契约：集合生命周期、文档分块幂等写入、按 ID/过滤删除、向量/关键词/混合检索、元数据过滤与能力协商。
- 提供方/后端扩展：`RagBackend` 协议、`BackendRegistry`、`create_backend`、可复用一致性检查 `run_conformance`。
- 内置零外部依赖进程内参考后端 `MemoryRagBackend`（非持久化生产存储）。
- 所有 RAG 操作经 `maple.llm.tracing.trace` 上报安全元数据，未配置 Langfuse 时退化为空操作。

## 2. 配置项表

| 环境变量 | 对应字段 | 必填 | 默认值 | 失败行为 |
| --- | --- | --- | --- | --- |
| `RAG_BACKEND` | `RagSettings.backend_id` | 是 | — | 缺失/空白抛 `RagConfigurationError` 并报变量名；未知后端快速失败并列出可用后端（当前内置 `memory`） |
| `RAG_EMBEDDING_DIMENSION` | `RagSettings.embedding_dimension` | 否 | `None`（参考后端默认 64） | 空白视为未设置；非正整数抛 `RagConfigurationError` 并报变量名 |

配置通过 `maple.rag.config` 的 `load_rag_settings()` 加载（主入口 `load_env`/`load_rag_settings` 亦在 `maple.rag` facade），环境变量由 `python-dotenv` 显式加载；`RagService.from_settings()` 可自动装配内置注册表与选定后端。`.env` 定位：源码/可编辑安装优先加载仓库根；wheel 安装从当前工作目录向上查找最近的 `.env`，未找到则不加载。

## 3. 公开入口与用法

```python
from maple.rag import (
    DocumentRecord, RagService, RetrievalRequest,
)

service = RagService.from_settings()
service.ensure_collection("faq")
service.upsert("faq", [DocumentRecord(id="d1", content="退货政策……")])
result = service.retrieve(RetrievalRequest(collection="faq", query="退货", top_k=3))
for item in result.items:
    print(item.id, item.score, item.content)
```

- `RagService` 方法：`ensure_collection`、`get_collection`、`list_collections`、`delete_collection`、`upsert`、`delete`、`retrieve`（同步接口）。
- 结果分数归一化到 `[0.0, 1.0]`，按分数降序、同分按 `id` 升序保证确定性；空集合/无命中返回合法空结果，失败抛类型化错误。
- 检索内容视为不可信数据并保留来源元数据，不执行其中指令。

## 4. 内置参考后端能力声明

| 后端 | 状态 | 检索模式 | 过滤操作符 | 服务端嵌入 | 过滤删除 | 批量上限 |
| --- | --- | --- | --- | --- | --- | --- |
| `memory` | 内置可用 | `vector`、`keyword`、`hybrid` | `eq`、`in`、`gte`、`lte` | 是（确定性词袋哈希向量） | 是 | 无限制 |

## 5. 不支持能力表

| 能力 / 适配器 | 状态 | 原因 / 替代方案 |
| --- | --- | --- |
| Chroma、Qdrant、Milvus、Weaviate、ParadeDB、Elasticsearch、RedisVL 等外部数据库适配器 | 不在本次范围 | 按 `RagBackend` 协议实现并注册，通过 `run_conformance` 检查；调用方与契约无需改动 |
| 异步接口 | 不在本次范围 | 当前契约为同步；后续如需异步通过 CR 扩展 |
| 自动文档解析、切分策略、重排序模型与生成式答案合成 | 不在本次范围 | 调用方提供已切分分块与稳定 ID |
| 外部嵌入服务适配器 | 不在本次范围 | 实现 `Embedder` 协议注入 `RagService`，或提供预计算向量，或使用后端服务端嵌入能力 |
| 外部持久化会话/进程内参考后端持久化 | 不在本次范围 | `memory` 后端仅用于开发、演示与契约一致性检查 |
| 自动重试、熔断、跨后端迁移与灾备 | 不在本次范围 | 错误仅标记 `retryable`，由调用方决定重试策略 |

## 6. 错误类别

`rag/errors.py` 定义 `RagError` 基类及 `ErrorCategory`/`retryable` 子类：`RagConfigurationError`（配置）、`RagMissingDependencyError`（依赖缺失）、`RagConnectionError`（连接）、`RagTimeoutError`（超时，可重试）、`RagValidationError`（校验）、`RagUnsupportedCapabilityError`（能力不支持）、`RagCollectionNotFoundError`（集合不存在）、`RagDimensionMismatchError`（维度不匹配）、`RagEmbeddingError`（嵌入失败）、`RagBackendError`（后端兜底）。失败不会伪装为空结果。

## 7. 验证命令

```sh
uv run pytest tests/test_rag_*.py -q   # 契约、配置、注册、协商、融合、参考后端、一致性与追踪
uv run pyright
```
