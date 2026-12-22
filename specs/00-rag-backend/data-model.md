# Data Model: 可插拔 RAG 检索后端统一接口

**Feature**: `002-rag-backend-interface` | **Date**: 2026-12-20 | **Plan**: [plan.md](./plan.md)

本文件定义 `src/maple/rag/` 的领域实体、字段、校验规则与关系。所有对外实体均为 Pydantic v2 冻结模型（`ConfigDict(frozen=True)`；含浮点字段的模型同时设置 `allow_inf_nan=False`），枚举使用 `StrEnum`。字段说明面向实现与测试验收，不替代公共契约文档 [contracts/rag-backend-contract.md](./contracts/rag-backend-contract.md)。

## 枚举

### RetrievalMode

| 值 | 含义 |
|---|---|
| `vector` | 向量语义检索 |
| `keyword` | 关键词/全文检索 |
| `hybrid` | 混合检索（返回单一融合排序列表） |

### FilterOperator

| 值 | 语义 | 必需性 |
|---|---|---|
| `eq` | 元数据字段精确等于标量值 | 所有后端必须支持 |
| `in` | 元数据字段属于非空标量列表 | 能力声明，可选 |
| `gte` | 元数据字段大于等于标量值（数值比较） | 能力声明，可选 |
| `lte` | 元数据字段小于等于标量值（数值比较） | 能力声明，可选 |

### ErrorCategory

| 值 | 含义 | 是否抛 `RagError` |
|---|---|---|
| `configuration` | 配置缺失/非法、后端未注册、能力声明与配置不一致 | 是 |
| `missing_dependency` | 已选后端缺少运行时依赖 | 是 |
| `connection` | 后端或外部服务不可用 | 是 |
| `timeout` | 后端操作超时 | 是 |
| `validation` | 请求/参数非法 | 是 |
| `unsupported_capability` | 请求的模式/过滤/删除能力不受支持且不可降级 | 是 |
| `collection_not_found` | 操作目标集合不存在 | 是 |
| `dimension_mismatch` | 向量维度与集合/配置维度不一致 | 是 |
| `embedding` | 嵌入生成失败 | 是 |
| `backend_error` | 未归类的后端失败（兜底包装） | 是 |
| `partial_failure` | 批量部分失败的报告态类别标识（不单独抛出） | 否 |

## 实体

### 1. RagSettings（检索配置）

| 字段 | 类型 | 必填 | 约束 / 说明 |
|---|---|---|---|
| `backend_id` | `str` | 是 | 非空；来自环境变量 `RAG_BACKEND`，去空白并转小写；未设置或为空时抛 `RagConfigurationError` 并包含 `RAG_BACKEND` |
| `embedding_dimension` | `int \| None` | 否 | 正整数；来自 `RAG_EMBEDDING_DIMENSION`，非法值抛 `RagConfigurationError` 并包含变量名 |

**校验规则**：配置由 `load_rag_settings()` 读取，内部调用 `dotenv` 加载但不要求 `.env` 存在；任何错误消息不得包含环境变量值（除可公开的变量名）。适配器专属连接配置由适配器使用 `require_env(name)` 自行读取。

---

### 2. BackendCapabilities（后端能力声明）

| 字段 | 类型 | 必填 | 约束 / 说明 |
|---|---|---|---|
| `backend_id` | `str` | 是 | 非空小写标识，必须与注册/配置一致 |
| `supported_modes` | `frozenset[RetrievalMode]` | 是 | 非空 |
| `supported_filter_operators` | `frozenset[FilterOperator]` | 是 | 必须包含 `eq` |
| `supports_server_embedding` | `bool` | 是 | 默认 `False`；为真时后端可对缺少向量的文本自行生成向量 |
| `supports_filter_delete` | `bool` | 是 | 默认 `False`；为真时允许按元数据过滤条件删除 |
| `max_batch_size` | `int \| None` | 否 | `None` 表示不声明上限；否则必须 `>= 1` |

**校验规则**：`supported_modes` 非空、`eq` 必须存在、`max_batch_size` 若存在必须为正整数；不满足时创建后端校验失败（`RagConfigurationError`）。

---

### 3. DocumentRecord（文档分块记录）

| 字段 | 类型 | 必填 | 约束 / 说明 |
|---|---|---|---|
| `id` | `str` | 是 | 非空且去除空白后非空；集合内唯一标识，由调用方提供 |
| `content` | `str` | 是 | 非空且去除空白后非空 |
| `metadata` | `dict[str, MetadataScalar]` | 否 | 默认 `{}`；值仅允许 `str \| int \| float \| bool`，浮点必须有限 |
| `vector` | `list[float] \| None` | 否 | 若提供必须非空且全部有限；长度必须与集合/配置维度一致 |

**不变量**：同一集合内同一 `id` 的写入按覆盖语义处理，不产生重复记录。

---

### 4. FilterCondition / MetadataFilter（元数据过滤）

| 字段 | 类型 | 必填 | 约束 / 说明 |
|---|---|---|---|
| `field` | `str` | 是 | 非空且去除空白后非空 |
| `operator` | `FilterOperator` | 是 | 默认 `eq` |
| `value`（条件） | `MetadataScalar \| list[MetadataScalar]` | 是 | `in` 要求非空列表且元素全为标量；其他操作符要求单个标量 |
| `conditions`（过滤器） | `list[FilterCondition]` | 是 | 至少 1 条；条件之间为逻辑 AND |

**校验规则**：所有操作符的并集必须被目标后端 `supported_filter_operators` 覆盖，否则抛 `RagUnsupportedCapabilityError`；过滤器不得被静默忽略。缺失字段的记录不匹配任何条件。

---

### 5. RetrievalRequest（检索请求）

| 字段 | 类型 | 必填 | 约束 / 说明 |
|---|---|---|---|
| `collection` | `str` | 是 | 非空且去除空白后非空 |
| `query` | `str \| None` | 条件 | `keyword` 与 `hybrid` 必填且非空白；`vector` 与 `query_vector` 至少提供一项（后端支持服务端嵌入或已配置嵌入器时 `query` 可满足） |
| `query_vector` | `list[float] \| None` | 条件 | 若提供必须非空且全部有限 |
| `mode` | `RetrievalMode` | 否 | 默认 `vector` |
| `top_k` | `int` | 否 | 默认 `5`；范围 `1..100` |
| `min_score` | `float \| None` | 否 | 若提供范围 `0.0..1.0` |
| `filter` | `MetadataFilter \| None` | 否 | 见上 |
| `allow_degradation` | `bool` | 否 | 默认 `False`；仅影响 `hybrid` 是否允许融合降级 |

**校验规则**：基础模式/文本/向量要求由模型校验器覆盖；向量来源缺失、维度不一致、能力不支持由服务层校验并抛出对应类型错误。

---

### 6. RetrievedDocument（检索结果条目）

| 字段 | 类型 | 必填 | 约束 / 说明 |
|---|---|---|---|
| `id` | `str` | 是 | 非空 |
| `content` | `str` | 是 | 非空（与写入内容一致） |
| `score` | `float` | 是 | `[0.0, 1.0]`，越高越相关，浮点有限 |
| `metadata` | `dict[str, MetadataScalar]` | 否 | 默认 `{}`；保留来源元数据 |

**排序不变量**：按 `score` 降序，分数相同按 `id` 升序；同一结果列表内 `id` 不重复。

---

### 7. RetrievalResult（检索结果）

| 字段 | 类型 | 必填 | 约束 / 说明 |
|---|---|---|---|
| `collection` | `str` | 是 | 目标集合 |
| `requested_mode` | `RetrievalMode` | 是 | 调用方请求模式 |
| `executed_mode` | `RetrievalMode` | 是 | 实际执行模式 |
| `degraded` | `bool` | 是 | 是否发生降级 |
| `degradation_reason` | `str \| None` | 条件 | `degraded=True` 时非空；否则必须为 `None` |
| `items` | `list[RetrievedDocument]` | 是 | 默认 `[]`；无命中时为空列表且 `degraded` 等字段仍如实反映执行情况 |

**校验不变量**：未降级时 `executed_mode == requested_mode`；降级时 `degradation_reason` 非空；全部条目的 `score` 在 `[0,1]` 且排序满足确定性规则。

---

### 8. CollectionInfo（集合信息）

| 字段 | 类型 | 必填 | 约束 / 说明 |
|---|---|---|---|
| `name` | `str` | 是 | 非空且去除空白后非空 |
| `dimension` | `int \| None` | 否 | 正整数或 `None`（集合尚未确定维度） |
| `document_count` | `int \| None` | 否 | 非负整数或 `None`（后端无法廉价统计时可为空） |

---

### 9. BatchWriteFailure / BatchWriteReport（批量写入报告）

| 字段 | 类型 | 必填 | 约束 / 说明 |
|---|---|---|---|
| `id`（失败项） | `str` | 是 | 失败的文档分块 ID |
| `category`（失败项） | `ErrorCategory` | 是 | 失败类别 |
| `message`（失败项） | `str` | 是 | 非空、脱敏后的可读原因 |
| `collection`（报告） | `str` | 是 | 目标集合 |
| `succeeded`（报告） | `list[str]` | 是 | 成功写入的 ID 列表（保持输入顺序、去重） |
| `failed`（报告） | `list[BatchWriteFailure]` | 是 | 失败项列表，默认 `[]` |
| `has_failures`（只读属性） | `bool` | 是 | `len(failed) > 0` |
| `partial_failure`（只读属性） | `bool` | 是 | 同时存在成功项与失败项 |

**校验规则**：`succeeded` 与 `failed` 中的 ID 不得重叠；全部项均失败也返回报告（`succeeded=[]`），不抛出整体异常；空输入由服务层提前校验拒绝。

---

### 10. DeleteResult（删除结果）

| 字段 | 类型 | 必填 | 约束 / 说明 |
|---|---|---|---|
| `collection` | `str` | 是 | 目标集合 |
| `requested_ids` | `list[str]` | 否 | 默认 `[]`；按 ID 删除时记录请求 ID；按过滤删除时为空 |
| `deleted_ids` | `list[str]` | 否 | 默认 `[]`；实际被删除的 ID（不存在的 ID 不列入） |
| `deleted_count` | `int` | 是 | 实际删除数量，`>= 0`；按过滤删除时仍准确统计 |

**不变量**：删除不存在的 ID 幂等成功（`deleted_ids` 不含该 ID，不报错）；按 ID 与按过滤条件必须二选一，由服务层校验。

---

### 11. RetrievalPlan（能力协商结果，内部模型）

| 字段 | 类型 | 必填 | 约束 / 说明 |
|---|---|---|---|
| `execution` | `Literal["native", "fusion_fallback"]` | 是 | 执行方式 |
| `executed_mode` | `RetrievalMode` | 是 | 实际执行模式 |
| `degraded` | `bool` | 是 | 是否降级 |
| `degradation_reason` | `str \| None` | 条件 | 降级时非空，否则 `None` |

**判定规则**：
- 请求模式在后端 `supported_modes` 中 → `native`，`executed_mode=请求模式`，`degraded=False`；
- 否则仅当请求为 `hybrid`、后端同时支持 `vector` 与 `keyword`、且 `allow_degradation=True` → `fusion_fallback`，`executed_mode=hybrid`，`degraded=True`，原因说明“后端不支持原生混合检索，已降级为向量与关键词结果融合”；
- 其余情况抛 `RagUnsupportedCapabilityError`，消息列出后端支持的模式。

---

### 12. ConformanceCheckResult / ConformanceReport（一致性检查报告）

| 字段 | 类型 | 必填 | 约束 / 说明 |
|---|---|---|---|
| `name`（检查项） | `str` | 是 | 检查项唯一名称（如 `capabilities_valid`、`collection_lifecycle`、`upsert_idempotent`） |
| `passed`（检查项） | `bool` | 是 | 是否通过 |
| `message`（检查项） | `str` | 是 | 失败原因或通过说明 |
| `report.passed`（报告属性） | `bool` | 是 | 所有检查项通过 |
| `report.results`（报告） | `list[ConformanceCheckResult]` | 是 | 按检查执行顺序 |
| `report.failed_names`（报告属性） | `list[str]` | 是 | 未通过检查项名称 |

**校验规则**：`run_conformance` 对每个检查独立捕获异常并继续执行；至少包含计划约定的必选检查项；参考后端全部检查必须通过。

---

### 13. BackendError 层次（异常模型，非 Pydantic）

| 类 | 映射 `ErrorCategory` | `retryable` 默认 |
|---|---|---|
| `RagError`（基类，属性 `category`, `retryable`, `message`） | 由子类指定 | `False` |
| `RagConfigurationError` | `configuration` | `False` |
| `RagMissingDependencyError` | `missing_dependency` | `False` |
| `RagConnectionError` | `connection` | `True` |
| `RagTimeoutError` | `timeout` | `True` |
| `RagValidationError` | `validation` | `False` |
| `RagUnsupportedCapabilityError` | `unsupported_capability` | `False` |
| `RagCollectionNotFoundError` | `collection_not_found` | `False` |
| `RagDimensionMismatchError` | `dimension_mismatch` | `False` |
| `RagEmbeddingError` | `embedding` | `False` |
| `RagBackendError` | `backend_error` | `False` |

**规则**：异常消息不得包含密钥值；服务层包装非 `RagError` 异常时仅使用异常类型名作为细节，不拼接原始异常消息；`retryable` 标识供调用方决定是否重试，自动重试不在本次范围。

## 关系

- `RagSettings` 1 : 1 `BackendRegistry` 选中后端；后端 1 : N `BackendCapabilities` 声明。
- `RagBackend`（协议）1 : N `CollectionInfo`；集合 1 : N `DocumentRecord`。
- `RetrievalRequest` → 1 个 `MetadataFilter`（可选）→ 1 : N `FilterCondition`；经能力协商得到 1 个 `RetrievalPlan`；执行产生 1 个 `RetrievalResult` → N 个 `RetrievedDocument`。
- `BatchWriteReport` → N 个 `BatchWriteFailure`；`DeleteResult` 由删除操作产生。
- `ConformanceReport` → N 个 `ConformanceCheckResult`；通过调用 `RagBackend` 公共方法产生。
- 所有服务层操作产生追踪记录（沿用 `maple.llm.tracing.trace`），不新增持久化实体。

## 状态与语义转换

- **集合生命周期**：不存在 →（`ensure_collection`）存在；`ensure_collection` 对已存在集合幂等，若显式维度与已有维度冲突抛 `RagDimensionMismatchError`；`delete_collection` 后回到不存在，对不存在集合删除幂等成功。
- **分块写入**：同一 `(collection, id)` 首次写入为新增；再次写入为覆盖（不产生重复项）；集合不存在时失败且不隐式创建集合。
- **检索模式协商**：`native` / `fusion_fallback` / `RagUnsupportedCapabilityError` 三选一，不允许静默降级；过滤操作符不在能力集内始终报错。
- **批量写入**：全部成功、部分成功、全部失败均通过 `BatchWriteReport` 表达，不因部分失败丢弃成功项。
