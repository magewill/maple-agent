# Research: 可插拔 RAG 检索后端统一接口

**Feature**: `002-rag-backend-interface` | **Date**: 2026-12-20 | **Plan**: [plan.md](./plan.md)

本文件记录实现方案的关键技术决策、依据与被否决的备选方案。所有未知项均依据 `spec.md` 的 Assumptions 与仓库现有约束关闭，无遗留 `[NEEDS CLARIFICATION]`。

## Decision 1: 模块归属为独立领域包 `src/maple/rag/`

- **Decision**: 新增顶层包 `src/maple/rag/`，不放入 `src/maple/llm/`，不修改既有 `src/maple/llm` 能力行为；追踪复用 `maple.llm.tracing.trace`。
- **Rationale**: 检索存储抽象与 Agent/模型调用是不同职责域。放入 `src/maple/llm` 会让 LLM 域同时承担存储契约与多数据库适配职责，违反原则 VI/VII，也会让后续适配器与模型工厂相互耦合。复用 `maple.llm.tracing.trace` 属于依赖共享抽象，符合原则 III/VII。
- **Alternatives considered**:
  - 放在 `src/maple/llm/rag/`：看似复用集中，但会使 `llm` 包职责混杂，并且后续数据库依赖容易污染 LLM 依赖面；仅追踪是真正共享的能力，通过抽象引用即可。
  - 合并进 `src/maple/llm/tools/`：工具定义域与存储后端域不同，会导致单文件承担多种职责，被原则 VII 禁止。

## Decision 2: 统一契约采用同步 `RagBackend` 协议 + Pydantic v2 数据模型

- **Decision**: 以 `typing.Protocol` 定义 `RagBackend` 与 `Embedder` 的方法契约；所有请求、响应、能力声明、报告与配置均为 Pydantic v2 冻结模型。初版接口为同步调用。
- **Rationale**: 现有 Agent、工具注册与追踪均为同步流程；同步契约简单、适配器易测试，且不引入额外运行模型。Pydantic v2 满足原则 II 并在边界完成参数校验。协议使适配器无需继承基类，降低耦合。
- **Alternatives considered**:
  - 抽象基类 `ABC`：需要适配器继承，跨包/第三方适配不够灵活，且易把共享实现带入契约。
  - 同时提供 sync/async 双接口：翻倍契约面与一致性检查项，超出当前规格；后续如有异步需求可通过 CR 扩展。
  - 用裸字典返回结果：无法保证字段类型与校验，违反原则 II。

## Decision 3: 服务门面负责编排，能力协商与融合独立成模块

- **Decision**: `RagService` 作为调用方唯一入口，负责输入校验、向量解析、能力协商调用、后端调用、异常封装与追踪；`negotiation.py` 负责纯函数式能力判定；`fusion.py` 负责 RRF 融合。调用方不直接实例化或调用具体后端。
- **Rationale**: 将“后端差异处理”集中在服务层，业务模块只依赖统一 API；协商与融合为纯逻辑，可独立单测且不依赖具体存储。符合原则 V/VI。
- **Alternatives considered**:
  - 把协商与融合写进每个适配器：每个数据库重复实现、行为不一致，且无法在参考实现外统一测试降级语义。
  - 把全部逻辑塞入 `RagService`：服务模块职责过载，违反单一职责并降低可测性。

## Decision 4: 检索模式、评分与混合检索降级策略

- **Decision**:
  - 支持 `vector`、`keyword`、`hybrid` 三种模式；后端在 `BackendCapabilities.supported_modes` 中如实声明。
  - 所有检索分数统一归一化到 `[0.0, 1.0]`，越高越相关；`min_score` 取值 `[0,1]`；排序按 `score` 降序，分数相同按 `id` 升序保证确定性。
  - 仅 `hybrid` 存在降级：当后端未声明原生 `hybrid`、但同时声明 `vector` 与 `keyword` 且请求 `allow_degradation=True` 时，服务分别调用两种模式并用 RRF 融合，结果标记 `degraded=True`、`executed_mode=hybrid` 与降级原因；否则抛出能力不支持错误，列出后端实际支持模式。`vector`/`keyword` 不支持时不降级，直接报错。
  - RRF 采用 `score = Σ 1/(k + rank)`（`k=60`，rank 从 1 开始），再按本次融合最大值归一化到 `[0,1]`；同 ID 合并，内容/元数据优先取向量通道结果；融合后应用 `min_score` 与 `top_k`。
- **Rationale**: 统一分数范围使切换后端时调用方的阈值语义不会静默漂移；限定仅混合模式降级避免把语义检索静默变成关键词检索；RRF 无需知道各通道原始分数量纲，适合跨后端一致实现。
- **Alternatives considered**:
  - 允许各后端返回任意量纲分数：阈值与排序不可跨后端比较，切换后端行为不可预期。
  - 任意模式都允许降级：会把语义检索静默降级为关键词检索，违反 FR-008 与用户预期。
  - 加权线性融合：需要额外权重配置且对原始分数尺度敏感，初版无此要求。

## Decision 5: 向量生成与存储解耦

- **Decision**: 通过 `Embedder` 协议解耦向量生成；服务按以下优先级解析向量：
  1. 请求/文档已提供向量（校验非空、有限、维度一致）；
  2. 配置了 `Embedder` 时调用 `embed_query` / `embed_documents`；
  3. 后端声明 `supports_server_embedding=True` 时传文本由后端生成；
  4. 以上均不满足时抛出 `RagValidationError` 并说明原因。
- 向量维度冲突（与配置维度或集合已知维度不一致）抛出 `RagDimensionMismatchError`；嵌入器异常包装为 `RagEmbeddingError`（类别 `embedding`），不泄露底层敏感细节。
- **Rationale**: 满足 FR-011；调用方可自带向量、接入统一嵌入器，或使用后端服务端嵌入能力；参考后端通过确定性本地哈希嵌入实现零依赖闭环，同时保留显式向量路径用于测试维度与适配器契约。
- **Alternatives considered**:
  - 要求所有后端自行生成嵌入：切换存储即被迫更换嵌入模型，且每个适配器重复实现。
  - 仅接受预计算向量：参考实现与本地验证需要额外嵌入服务，违背零外部依赖参考实现目标。

## Decision 6: 配置与后端选择采用环境变量 + 懒加载注册表

- **Decision**:
  - `RagSettings` 由 `load_rag_settings()` 从环境变量加载：`RAG_BACKEND` 必填（去空白并小写规范化），`RAG_EMBEDDING_DIMENSION` 可选（正整数）；缺失/非法抛出 `RagConfigurationError` 并报出变量名。
  - 适配器专属连接参数由适配器自己的配置加载负责，统一使用 `maple.rag.config.require_env` 读取并报出缺失变量名；通用配置层不枚举数据库字段，从而支持任意新后端。
  - `BackendRegistry` 保存 `backend_id -> 懒加载 loader(settings) -> RagBackend`；`factory.py` 作为组合根仅登记内置后端的懒加载函数（内存后端在 loader 被调用时才 import 其模块）。`create_backend(settings, registry=None)` 解析未知后端时列出已注册 ID；loader 抛出 `ImportError`/`ModuleNotFoundError` 映射为 `RagMissingDependencyError`；创建后校验 `capabilities.backend_id` 与所选 ID 一致，否则 `RagConfigurationError`。
  - 不设置可变全局注册表；需要扩展注册时由调用方传入自定义 `BackendRegistry`，或在组合根 `factory.py` 增加一条懒加载登记，不修改契约、调用方或其他适配器。
- **Rationale**: 满足 FR-012/FR-013/FR-014 与 SC-010；懒加载避免未启用后端的依赖缺失影响启动；无全局可变状态符合原则 VII 的显式接口通信要求。
- **Alternatives considered**:
  - 启动时 import 所有内置适配器：任一可选数据库依赖缺失即导致全部不可用，违反 FR-014。
  - 单一连接 URL 通用配置：不同数据库参数差异大且易迫使通用配置层膨胀；由适配器读取各自带前缀的环境变量更可扩展。
  - 模块级全局单例注册表：隐式共享状态、测试隔离困难。

## Decision 7: 类型化错误与安全边界

- **Decision**: 定义 `RagError` 基类（含 `category: ErrorCategory`、`retryable: bool`、可选安全上下文）及子类：配置、依赖缺失、连接、超时、校验、能力不支持、集合不存在、维度不匹配、嵌入、后端错误。批量部分失败通过 `BatchWriteReport.failed` 逐项返回，不抛出整体异常。`RagService` 捕获非 `RagError` 的后端/嵌入器异常并包装为 `RagBackendError` / `RagEmbeddingError`，消息仅包含异常类型名，不拼接原始 `str(exc)`；适配器负责把 SDK 错误转换为类型化错误并自行脱敏。检索结果视为不可信数据，接口不执行其中内容。
- **Rationale**: 满足 FR-015/FR-016/FR-020 与 SC-005/SC-009；统一包装避免第三方 SDK 异常消息意外携带连接串或凭据；脱敏责任在离 SDK 最近的适配器层，服务层提供兜底。
- **Alternatives considered**:
  - 直接透传底层异常：调用方需要识别各数据库 SDK 异常类型，且易泄露密钥。
  - 所有错误统一为 `RuntimeError`：无法区分不可重试的校验错误与可重试的连接/超时错误。

## Decision 8: 参考后端为确定性进程内实现

- **Decision**: `MemoryRagBackend`（ID `memory`）使用内存字典保存集合与分块，仅依赖标准库。能力声明：支持全部三种检索模式、全部过滤操作符（`eq`/`in`/`gte`/`lte`）、过滤删除、服务端嵌入；不设批量上限（`max_batch_size=None`）。默认维度 64（可由创建参数/配置覆盖）。服务端嵌入采用确定性哈希词袋向量（标准库 `hashlib`），关键词检索采用查询词覆盖率，分数归一化到 `[0,1]`，混合检索使用共享 RRF 融合。集合需先 `ensure_collection`；集合不存在时写入/检索/删除文档抛 `RagCollectionNotFoundError`；`delete_collection` 对不存在集合幂等成功；同一 ID 写入覆盖；返回数据为深拷贝避免外部修改。
- **Rationale**: 满足 FR-018/FR-019；确定性无随机性便于断言；零外部依赖、零网络，支撑离线单测与一致性检查在 60 秒内完成。其本地嵌入仅用于演示与测试，不作为生产嵌入实现。
- **Alternatives considered**:
  - 使用真实嵌入模型或第三方向量库作为参考实现：需要密钥/网络/额外依赖，违反零外部依赖假设。
  - 参考实现直接返回固定顺序：无法验证按分数排序、阈值与过滤等契约行为。

## Decision 9: 契约一致性套件为框架无关可复用模块

- **Decision**: `src/maple/rag/conformance.py` 提供 `run_conformance(backend_factory, backend_id=None) -> ConformanceReport`，不依赖 pytest，也不访问网络。检查项覆盖：能力声明合法性（`backend_id` 匹配、模式非空、必须支持 `eq`、批量上限正数）、集合生命周期与集合不存在错误、空集合检索结果、幂等写入与重复 ID 覆盖、排序/分数范围 `[0,1]`、已声明模式检索、已声明过滤操作符（含 `eq`）、按 ID 删除含不存在 ID 幂等、过滤删除（若声明支持）以及清理创建的测试集合。每个检查独立捕获异常并记录结果；套件使用唯一集合名避免污染。测试层用 `tests/test_rag_conformance.py` 在 `memory` 后端上断言全部通过。
- **Rationale**: 满足 FR-019 与 SC-003/SC-004；框架无关使未来适配器仓库或 CI 可直接调用，不强绑 pytest。
- **Alternatives considered**:
  - 仅提供 pytest 用例文件：外部适配器复用成本高且强依赖测试框架版本。
  - 只写若干零散单测：无法作为契约验收工具，新增后端易遗漏必选行为。

## Decision 10: 追踪接入与安全记录策略

- **Decision**: `RagService` 对 `ensure_collection`、`get_collection`、`delete_collection`、`list_collections`、`upsert`、`delete`、`retrieve` 全部使用 `with trace("rag.<operation>", input=...)`；输入仅记录后端 ID、集合名、操作计数、模式、top_k、过滤操作符数量、是否允许降级等安全元数据，禁止记录文档内容、查询原文、向量与密钥；输出记录结果计数、成功/失败数、实际执行模式、是否降级、耗时外的不敏感状态。追踪未配置时由既有 `trace` 自动退化为空操作。
- **Rationale**: 满足 FR-017 与 SC-008；复用 `maple.llm.tracing.trace` 避免平行追踪栈，符合原则 III/V。
- **Alternatives considered**:
  - 在 `src/maple/rag` 新建独立追踪模块/直连 Langfuse：违反原则 III 与 V。
  - 记录完整文档/查询内容便于调试：可能泄露敏感数据，与约束冲突；后续如需内容审计应另行脱敏配置。

## Decision 11: 测试策略与离线保障

- **Decision**: 全部为 `pytest` 单元测试；`tests/conftest.py` 的自动隔离夹具扩展为同时屏蔽 `maple.rag.config.load_env` 并清理 `RAG_BACKEND`、`RAG_EMBEDDING_DIMENSION` 环境变量；使用测试替身后端验证部分失败、意外异常包装、能力不足、降级与追踪参数等场景。所有测试不依赖 `.env`、网络或外部服务；不新增依赖。
- **Rationale**: 满足宪法开发工作流与 FR-019/SC-004/SC-008/SC-009；保证本地与 CI 可重复。
- **Alternatives considered**:
  - 启动真实数据库容器做单元测试：引入外部依赖、超出交付范围且违背离线单测约束。

## NEEDS CLARIFICATION 关闭情况

Technical Context 中无未决项。规格中的“接口”范围、具体数据库适配器归属、嵌入解耦、同步契约、分数归一化与降级策略均已在上述决策及 `spec.md` Assumptions 中明确，无需向用户追加澄清。
