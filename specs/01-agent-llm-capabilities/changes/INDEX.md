# 变更记录索引

| 编号 | 类型 | 状态 | 影响 | 标题 | 日期 |
| --- | --- | --- | --- | --- | --- |
| CR-20261220-235010 | clarification | applied | spec.md#FR-005、FR-014、FR-018、FR-025、SC-002、SC-005、SC-009、Assumptions | 澄清 Agent 与 LLM 能力规格（Session 2026-12-20） | 2026-12-20 |
| CR-20261222-091454 | task | applied | spec.md#FR-004、FR-008、FR-014、FR-018、FR-019、FR-020、FR-021、FR-022、FR-023、FR-025、contracts/data-model/docs | 修复需求实现评审发现的问题 | 2026-12-22 |
| CR-20261222-104929 | task | applied | src/llm/mcp/*、errors、exports、pyproject.toml、uv.lock、tests、docs、contracts | 新增 MCP 工具源基座 | 2026-12-22 |
| CR-20261222-112414 | task | applied | spec.md#FR-028、data-model、contracts、docs、src/llm/mcp/*、contracts.py、tools/registry.py、errors.py、tests、pyproject/uv.lock、pyrightconfig | 修复 MCP 实现核对发现的问题 | 2026-12-22 |
| CR-20261222-142727 | task | applied | pyproject.toml、LICENSE、src/maple/llm/config.py、src/maple/rag/config.py、py.typed、tests、README、docs | 修复 wheel 打包与库模式导入适配问题 | 2026-12-22 |
| CR-20261222-150524 | task | applied | pyproject.toml、uv.lock、src/maple/**、tests、README、docs、specs、constitution | 迁移统一 maple 命名空间并收敛包入口 facade（0.2.0 破坏性变更） | 2026-12-22 |
| CR-20261222-152154 | task | applied | pyproject.toml、uv.lock、src/maple/main.py、src/maple/llm/tools/{weather,order,after_sales}.py、tests、README、docs、specs、constitution | 移除演示入口与业务示例工具（0.3.0 破坏性变更） | 2026-12-22 |
| CR-20261222-152939 | task | applied | pyproject.toml、uv.lock、README.md、tests/test_packaging.py、history | 分发名重命名为 maple-agent（0.4.0） | 2026-12-22 |
| CR-20261222-200420 | task | applied | src/maple/llm/client.py、tests/test_llm_client.py、README.md、docs/llm开发手册.md、contracts、pyproject.toml、uv.lock | 将模型调用客户端重构为 OOP 服务类 LLMClient（0.5.0） | 2026-12-22 |
| CR-20261222-201712 | task | applied | src/maple/llm/{config,factory,tracing,conformance}.py、src/maple/rag/{config,factory,negotiation,fusion,conformance}.py、tests、docs、contracts、pyproject.toml、uv.lock | 将其余核心模块重构为 OOP 服务类（0.6.0） | 2026-12-22 |
| CR-20261222-210935 | bugfix | applied | src/maple/llm/{client,config,factory,tracing}.py、src/maple/rag/{config,factory,fusion}.py、tests、README.md、pyproject.toml、uv.lock | 修复 OOP 重构审查发现的问题（0.6.1） | 2026-12-22 |
| CR-20261222-224500 | task | applied | src/maple/llm/{testing,contracts,agent,tracing,client,agent_conformance}.py、src/maple/llm/tools/registry.py、tests、tests/llm_fakes.py（删除）、README/docs、pyproject.toml、uv.lock、specs | 沉淀测试替身、审批便捷 API、细粒度追踪与 Agent 验证器（0.7.0） | 2026-12-22 |
| CR-20261222-231500 | task | applied | src/maple/llm/{verification,agent_conformance,contracts,agent,client,testing}.py、tests、README/docs、specs | 新增通用验证执行框架、验证器筛选/诊断、配置卫生、服务生命周期与工具调用消息构造器（0.7.0 补充） | 2026-12-22 |
