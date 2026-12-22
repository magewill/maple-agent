# RAG Backend Interface Contract

**Feature**: `002-rag-backend-interface` | **Date**: 2026-12-20 | **Plan**: [plan.md](./plan.md)

本契约规定 `src/maple/rag/` 对调用方与后续数据库适配器公开的接口、配置、能力协商、错误与扩展规则。数据模型字段与校验细则见 [data-model.md](../data-model.md)；本文件聚焦行为契约与实现者义务。

## 1. 调用方公共入口

调用方 MUST 仅通过 `RagService` 与 `contracts.py` 公开的数据模型访问检索能力，不得直接导入某个后端模块或数据库 SDK。

### RagService 方法

| 方法 | 输入 | 输出 | 行为要点 |
|---|---|---|---|
| `RagService(backend, embedder=None)` | `RagBackend`、可选 `Embedder` | 实例 | 直接注入后端用于测试或自定义装配 |
| `RagService.from_settings(settings=None, embedder=None, registry=None)` | 可选 `RagSettings`、`Embedder`、`BackendRegistry` | 实例 | 未提供 settings 时调用 `load_rag_settings()`；未提供 registry 时使用内置懒注册表 |
| `capabilities`（属性） | — | `BackendCapabilities` | 返回已选后端的能力声明 |
| `ensure_collection(collection, dimension=None)` | 集合名、可选正整数维度 | `CollectionInfo` | 维度未指定时使用 `RagSettings.embedding_dimension`（若有）；幂等；维度冲突抛 `RagDimensionMismatchError` |
| `get_collection(collection)` | 集合名 | `CollectionInfo` | 不存在抛 `RagCollectionNotFoundError` |
| `list_collections()` | — | `list[CollectionInfo]` | 按集合名升序返回 |
| `delete_collection(collection)` | 集合名 | `None` | 不存在时幂等成功 |
| `upsert(collection, documents)` | 非空 `Sequence[DocumentRecord]` | `BatchWriteReport` | 校验批量上限与向量来源；逐项结果；幂等覆盖；集合不存在抛 `RagCollectionNotFoundError` |
| `delete(collection, *, ids=None, filter=None)` | 集合名；`ids` 与 `filter` 二选一 | `DeleteResult` | 同时提供或都未提供抛 `RagValidationError`；不可用过滤删除/操作符抛 `RagUnsupportedCapabilityError`；不存在 ID 幂等；集合不存在抛 `RagCollectionNotFoundError` |
| `retrieve(request)` | `RetrievalRequest` | `RetrievalResult` | 完整校验、能力协商、向量解析、降级融合、确定性排序与追踪 |

约束：

- 查询、过滤、检索结果不构成指令执行；检索到的 `content` MUST 作为不可信数据返回并保留来源元数据。
- 空集合或过滤无命中的合法检索 MUST 返回 `RetrievalResult(items=[])`（非错误）；连接失败、超时、校验失败、能力不支持、集合不存在 MUST 抛类型化错误。
- 所有操作 MUST 通过 `maple.llm.tracing.trace` 记录安全元数据（操作名 `rag.<operation>`），未配置 Langfuse 时为空操作；输入输出不得包含文档内容、查询原文、向量、密钥或完整连接串。
- RAG 相关职责提供 OOP 服务类：`RagConfig`（配置加载）、`RagFactory`（后端注册表/构造）、`CapabilityNegotiator`（能力协商）、`ReciprocalRankFusion`（结果融合）、`RagConformanceRunner`（契约一致性检查）；模块级函数保留为兼容委托入口。

## 2. 后端适配器协议（`RagBackend`）

适配器 MUST 实现 `src/maple/rag/backend.py` 中的 `RagBackend` 协议，并满足下列行为契约：

| 成员 | 签名 | 实现义务 |
|---|---|---|
| `capabilities` | `-> BackendCapabilities` | 如实声明标识、模式、过滤操作符、服务端嵌入、过滤删除与批量上限；`backend_id` 必须等于注册标识；必须支持 `eq` |
| `ensure_collection` | `(collection: str, dimension: int | None = None) -> CollectionInfo` | 幂等创建/返回集合；显式维度冲突抛 `RagDimensionMismatchError` |
| `get_collection` | `(collection: str) -> CollectionInfo` | 不存在抛 `RagCollectionNotFoundError` |
| `list_collections` | `() -> list[CollectionInfo]` | 返回全部集合信息，按名称升序 |
| `delete_collection` | `(collection: str) -> None` | 删除集合及其中全部分块；不存在幂等成功 |
| `upsert` | `(collection: str, documents: Sequence[DocumentRecord]) -> BatchWriteReport` | 集合不存在抛 `RagCollectionNotFoundError`；按 `(collection, id)` 覆盖写；不得因部分项失败丢弃成功项；返回逐项结果；若后端不支持服务端嵌入，调用方保证提供向量（服务层已解析），若支持则允许 `DocumentRecord.vector is None` |
| `delete` | `(collection: str, *, ids: Sequence[str] | None = None, filter: MetadataFilter | None = None) -> DeleteResult` | 集合不存在抛 `RagCollectionNotFoundError`；不存在 ID 不报错；过滤删除仅在能力声明为真时执行，否则抛 `RagUnsupportedCapabilityError` |
| `retrieve` | `(request: RetrievalRequest) -> list[RetrievedDocument]` | 仅承诺能力声明中的模式；收到未声明模式 MUST 抛 `RagUnsupportedCapabilityError`；结果分数 MUST 在 `[0.0, 1.0]`、按分数降序且同分按 `id` 升序、同列表 `id` 唯一；应用 `filter`、`top_k`、`min_score`；`keyword` 必需 `query`；`vector` 必需 `query_vector` 或后端支持服务端嵌入时的 `query`；`hybrid` 原生实现需要文本与向量（或服务端嵌入能力），具体由服务层按能力组装 |
| 错误 | 所有失败 | MUST 抛出 `RagError` 子类并给出 `ErrorCategory` 与 `retryable`；不得把失败伪装为空结果；错误消息 MUST 脱敏（不含密钥/完整连接串）；建议在适配器内把 SDK 异常转换为类型化错误 |

> 后端无需负责混合降级、过滤操作符能力校验、嵌入器调用与服务级追踪；这些由 `RagService` 统一处理。适配器接收到的 `RetrievalRequest` 一定是其已声明支持的模式（原生路径）或单通道请求（融合降级路径）。

## 3. 向量解析与嵌入契约（`Embedder`）

```text
Embedder.embed_query(text: str) -> list[float]
Embedder.embed_documents(texts: Sequence[str]) -> list[list[float]]
```

服务层向量解析顺序：

1. 请求/文档已携带向量：校验非空、有限，服务层若已知配置维度则校验维度；
2. 存在 `Embedder`：对查询调用 `embed_query`，对缺少向量的文档批量调用 `embed_documents`（保持数量与顺序一致，校验返回向量非空、有限与长度）；
3. 后端 `supports_server_embedding=True` 且存在文本：允许向量为 `None`，由后端基于文本生成；
4. 以上皆不满足：`RagValidationError`，消息说明需要提供向量、配置嵌入器或选择支持服务端嵌入的后端。

维度冲突（与 `RagSettings.embedding_dimension` 或集合已知维度不一致）MUST 抛 `RagDimensionMismatchError`；嵌入器抛出的非 `RagError` 异常包装为 `RagEmbeddingError`。

## 4. 能力协商契约

| 场景 | 结果 |
|---|---|
| 请求模式 ∈ `supported_modes` | 原生执行；`degraded=False`、`executed_mode=请求模式` |
| 请求模式 = `hybrid`，后端未声明 `hybrid`，但同时声明 `vector` 与 `keyword`，且 `allow_degradation=True` | 分别执行向量与关键词检索并 RRF 融合；`degraded=True`、`executed_mode=hybrid`、`degradation_reason` 非空 |
| 请求模式 = `hybrid`，不满足上述降级条件，或 `allow_degradation=False` | 抛 `RagUnsupportedCapabilityError`，消息列出后端支持的模式 |
| 请求模式 = `vector` 或 `keyword` 不受支持 | 始终抛 `RagUnsupportedCapabilityError`（不降级） |
| 过滤条件包含后端未声明的操作符 | 始终抛 `RagUnsupportedCapabilityError`（不降级、不忽略过滤） |
| 按过滤条件删除且 `supports_filter_delete=False` | 抛 `RagUnsupportedCapabilityError` |

### 混合融合算法（服务层降级路径与参考后端共用）

- 通道查询：分别以 `vector` 与 `keyword` 请求同集合，查询向量/文本按向量解析规则准备，`top_k` 同请求值，`min_score=None`，同一 `filter`；
- 融合：对每个通道按排名（1 起始，`k=60`）累加 `1/(k+rank)`，按 `id` 合并；若同一 `id` 同时出现，优先采用向量通道的 `content`/`metadata`；
- 归一化：将融合原始分除以本次融合最大值，映射到 `[0.0, 1.0]`（无结果时返回空列表）；
- 过滤与截断：先应用请求的 `min_score`（若有），再按融合分数降序。融合分数按归一化降序排序，分数相同按 `id` 升序，并截断到 `top_k`；
- 返回：`RetrievalResult(requested_mode=hybrid, executed_mode=hybrid, degraded=True, degradation_reason=...)`。

## 5. 配置契约

| 环境变量 | 必填 | 说明 |
|---|---|---|
| `RAG_BACKEND` | 是 | 选择已注册后端；去空白并小写；未设置/为空抛 `RagConfigurationError` 并包含 `RAG_BACKEND` |
| `RAG_EMBEDDING_DIMENSION` | 否 | 正整数；必须为可解析正整数，否则 `RagConfigurationError` 并包含变量名 |
| 适配器专属变量 | 由适配器决定 | 由适配器使用 `maple.rag.config.require_env(name)` 读取；缺失时报出变量名；禁止在错误中包含值 |

规则：

- 通过 `python-dotenv` 加载项目根 `.env`（允许不存在）；测试与静态检查不依赖 `.env`。
- 未配置/未知后端 MUST 在创建后端时快速失败（不落到默认数据库）；错误消息包含已注册后端列表。
- 已选后端的懒加载器抛出 `ImportError`/`ModuleNotFoundError` 时映射为 `RagMissingDependencyError`，消息包含后端标识与缺失模块名（不包含敏感配置）；未启用后端的缺失依赖不得被导入或影响当前后端。

## 6. 后端注册与扩展契约

- `BackendRegistry` 提供：`register(backend_id, loader)`、`get(backend_id)`、`ids()`、`create(settings)`；
  - 标识规范化：去空白、小写；重复注册抛 `RagConfigurationError`；空标识抛 `RagConfigurationError`；
  - `ids()` 返回升序列表；`get` 未命中抛 `RagConfigurationError`，消息包含可用标识；
  - `create(settings)` 调用 `loader(settings)`，捕获 `ImportError`/`ModuleNotFoundError` 转为 `RagMissingDependencyError`，校验返回后端的 `capabilities.backend_id` 与所选标识一致。
- `factory.create_backend(settings, registry=None)` 使用内置注册表（当前仅登记 `memory` 的懒加载器）；新适配器接入只需：
  1. 在 `src/maple/rag/backends/<name>.py` 实现 `RagBackend`（厂商 SDK 在 loader 被调用后或方法内延迟导入）；
  2. 在组合根 `factory.py` 增加一条懒加载登记（或调用方传入自定义 `BackendRegistry`）；
  3. 使用 `run_conformance` 通过必选契约检查并在环境中设置 `RAG_BACKEND=<name>` 及所需变量。
- 接入 MUST NOT 修改 `RagService`、`contracts.py`、`negotiation.py`、`fusion.py`、其他适配器或调用方业务代码。

## 7. 参考后端（`memory`）契约

- 标识：`memory`；支持 `vector`、`keyword`、`hybrid`；支持 `eq`、`in`、`gte`、`lte`；`supports_server_embedding=True`；`supports_filter_delete=True`；`max_batch_size=None`；默认维度 64（可由 `ensure_collection(dimension=...)` 或配置覆盖）。
- 数据仅保存在进程内，不跨进程/重启持久化，非线程安全保证；用于开发、演示与契约测试。
- 服务端嵌入使用确定性词袋哈希向量（标准库），关键词分数为查询词覆盖率，分数均归一化到 `[0,1]`；显式提供向量时按向量余弦相似度（截断到 `[0,1]`）检索，维度不一致抛 `RagDimensionMismatchError`。
- 集合未创建时写入/检索/删除分块抛 `RagCollectionNotFoundError`；`delete_collection` 不存在时幂等成功；同一 ID 覆盖写；返回深拷贝。

## 8. 契约一致性套件契约

- 模块：`src/maple/rag/conformance.py`；公共函数 `run_conformance(backend_factory, *, backend_id=None) -> ConformanceReport`。
- `backend_factory` 为无参可调用对象，返回待验证的 `RagBackend` 实例；套件不依赖 pytest、网络或外部服务，使用唯一测试集合名并在结束时清理。
- 必选检查项至少包含：`capabilities_valid`、`collection_lifecycle`、`missing_collection_error`、`empty_retrieval`、`upsert_idempotent`、`retrieval_modes_and_scores`、`metadata_filter_eq`、`declared_filter_operators`、`delete_by_ids_idempotent`、`filter_delete_if_supported`、`scores_and_order_invariants`。
- `ConformanceReport` 含逐项 `ConformanceCheckResult(name, passed, message)`、`passed` 属性与 `failed_names` 属性；单项失败不中断后续检查。
- 验收：参考后端必须全部通过；新增适配器 MUST 在本地（无需真实外部服务即可运行的替身实现除外）或测试环境中通过全部必选检查。

## 9. 错误契约摘要

| 类别 | 典型触发 | 行为 |
|---|---|---|
| `configuration` | `RAG_BACKEND` 缺失/未知、重复/非法注册、维度配置非法、能力声明不一致 | 创建/加载阶段快速失败，含变量名或可用后端列表 |
| `missing_dependency` | 已选后端 loader 导入失败 | 创建阶段失败，指出后端与缺失模块 |
| `connection` / `timeout` | 外部服务不可用、超时 | 操作阶段失败，`retryable=True`；不得返回空结果 |
| `validation` | 空输入、非法 `top_k`/`min_score`、过滤值形状非法、`ids`/`filter` 非二选一、缺少向量来源 | 触达后端前失败 |
| `unsupported_capability` | 模式/过滤操作符/过滤删除不支持且不可降级 | 失败并列出支持项 |
| `collection_not_found` | 对未创建集合执行写入/检索/按 ID 或过滤删除 | 失败；与空集合区分 |
| `dimension_mismatch` | 向量维度与配置/集合不一致 | 失败，不写入脏数据 |
| `embedding` | 嵌入器调用失败 | 失败，包装异常且不泄露敏感详情 |
| `backend_error` | 未归类的后端异常 | 服务层兜底包装，仅含异常类型名 |
| `partial_failure` | 批量写入部分/全部失败 | 返回 `BatchWriteReport.failed`，不整体抛异常 |

所有错误消息 MUST 可读、可定位且脱敏；错误/日志/追踪 MUST NOT 出现密钥值或完整连接串。
