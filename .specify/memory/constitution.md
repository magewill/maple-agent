<!--
Sync Impact Report
- Version change: 1.1.0 -> 1.2.0
- Rationale: MINOR bump. Clarifies the LangChain v1 Agent standard to require
  `langchain.agents.create_agent` with the `system_prompt` parameter and centralized Agent
  construction, and adds a principle for domain-oriented module organization of tools and
  supporting modules.
- Modified principles:
  I. LangChain v1 Agent Standard (NON-NEGOTIABLE)
- Added principles:
  VII. Domain-Oriented Module Organization
- Removed principles: none
- Added sections: none
- Removed sections: none
- Migration note: Existing Agent code already uses `langchain.agents.create_agent` and
  `system_prompt`; documentation references to `systemPrompt` map to `system_prompt`.
  Tool definitions previously collected in `src/llm/tools.py` are split into per-domain
  modules under `src/llm/tools/`.
- Follow-up TODOs: none (amendment date set to the current date)
-->

# test Constitution

## Core Principles

### I. LangChain v1 Agent Standard (NON-NEGOTIABLE)

The project runs on Python >= 3.12 and LangChain >= 1.7.0.

- Every Agent MUST be created through `create_agent` imported from `langchain.agents`.
- Agent construction and execution MUST be centralized in the Agent domain module
  (`src/llm/agent.py`). Business and feature modules MUST NOT call `create_agent` directly
  or implement their own tool-calling loops.
- The system prompt MUST be passed via the `system_prompt` parameter of `create_agent`.
- Legacy v0.x `createReactAgent`, the v0.x `prompt` parameter, and other non-v1 Agent
  construction APIs MUST NOT be used in any new or modified code.
- Model providers MUST be accessed through `langchain-gemini` and `langchain-openai`.
- Model selection MUST be centralized in a single configuration/factory layer. Business and
  feature modules MUST NOT instantiate vendor clients directly.

Rationale: LangChain v1 is the supported API surface; pinning Agent construction to
`langchain.agents.create_agent` keeps orchestration behavior consistent and avoids
deprecated v0.x paths and duplicated tool-calling loops.

### II. Pydantic v2 Data Contracts

- Every data model MUST be defined with Pydantic v2, including request/response schemas,
  tool inputs and outputs, and configuration models.
- Ad-hoc dictionaries or tuples MUST NOT cross module boundaries where a Pydantic model is
  the contract.
- Fields MUST declare explicit types and descriptions where the model is exposed to an LLM
  or an external caller.

Rationale: Pydantic v2 provides runtime validation and generated schemas; a single modeling
standard makes contracts testable and prevents untyped data drift.

### III. Langfuse v5 Observability

- All LLM calls and key trace data MUST be reported through Langfuse v5 (>= 5.3.0).
- Underlying dependencies MUST satisfy Langfuse v5 minimums: Python >= 3.11,
  `langchain-core` >= 1, `openai` >= 1.0.
- LLM invocations MUST flow through the project's tracing abstraction layer (currently
  `src/llm/tracing.py`: `trace`, `build_callbacks`, `flush_tracing`) rather than scattering
  direct Langfuse SDK calls across business logic.
- Short-lived processes MUST call `flush_tracing()` before exit so buffered traces are not
  lost.
- When Langfuse credentials are absent, tracing MUST degrade to a no-op without breaking
  the primary workflow.

Rationale: Complete traces are required for debugging and evaluation of agent behavior;
centralizing reporting keeps instrumentation consistent and swappable.

### IV. Environment-Driven Configuration and Secrets Hygiene

- All API keys and environment-dependent configuration MUST be loaded from environment
  variables via `python-dotenv`.
- Secrets MUST NOT be hardcoded in source code, notebooks, tests, or committed files.
- `.env` MUST remain ignored by version control; repositories MUST NOT require a local
  `.env` to pass static checks or unit tests.
- Missing required environment variables MUST fail fast with a clear error that names the
  variable.

Rationale: Credential leakage is a critical risk, and environment-driven config keeps the
same code portable across developer machines and deployment targets.

### V. Layered Architecture Boundaries

- LLM invocation, tool execution, and observability reporting MUST each live behind an
  explicit abstraction layer.
- Business logic MUST NOT tightly couple to LangChain or Langfuse API call details.
- Tool functions MUST have a stable, typed interface and MUST be independently testable
  without invoking a real model.
- New features that require cross-layer changes MUST keep dependency direction pointing
  from business logic toward abstractions, not the reverse.

Rationale: Clear boundaries allow provider changes, trace backend changes, and test
doubles without rewriting feature code.

### VI. Code Organization and Module Boundaries

- Every module, class, and function MUST have a single, clearly stated responsibility
  (Single Responsibility Principle) and one primary reason to change.
- Source code MUST be organized by responsibility: each package or module under `src/`
  groups code serving one cohesive role (for example configuration, LLM invocation, tool
  definitions, tracing, or application entry flow).
- Unrelated responsibilities MUST NOT be merged into the same file, module, or class.
  Combining LLM calls, tool execution, observability, configuration loading, and CLI or
  business flow in a single module is prohibited.
- A new responsibility MUST be implemented in its own dedicated module, or added to an
  existing module whose single responsibility already covers it; it MUST NOT be appended
  to an unrelated module.
- A module that accumulates a second distinct responsibility MUST be split into focused
  modules before more behavior is added to it.
- Modules with distinct responsibilities MUST communicate through explicit, typed
  interfaces (see Principles II and V), not through shared mutable global state or hidden
  side effects.

Rationale: Responsibility-based organization keeps modules cohesive and independently
testable, limits the blast radius of changes, and prevents monolithic files where unrelated
concerns become tightly coupled and hard to evolve.

### VII. Domain-Oriented Module Organization

- Source code MUST be organized by business domain and functional domain. A single file
  MUST NOT mix tools, data contracts, or logic from multiple unrelated business domains.
- Each business domain MUST own a dedicated module or package that keeps its data
  contracts, tool definitions, and domain data access/logic together (for example,
  `src/llm/tools/weather.py`, `src/llm/tools/order.py`,
  `src/llm/tools/after_sales.py`).
- Adding a new business domain MUST add a new domain module and register/export it through
  the domain package aggregator; it MUST NOT append the new domain to an existing domain
  module or recreate a multi-domain `tools.py`.
- Cross-domain calls MUST go through the providing domain's public typed functions or
  contracts. Modules MUST NOT read another domain's private (`_`-prefixed) state or
  duplicate another domain's models/data.
- Package `__init__.py` files MUST only aggregate exports and MUST NOT contain business
  logic.
- Functional domains MUST likewise be split into dedicated modules: Agent orchestration
  (`src/llm/agent.py`), base chat/structured invocation (`src/llm/client.py`), message
  conversion and trace serialization (`src/llm/messages.py`), tool registration/execution
  (`src/llm/tools/registry.py`), configuration (`src/llm/config.py`,
  `src/llm/factory.py`), and tracing (`src/llm/tracing.py`).
- Domain modules MUST depend on shared abstractions (Pydantic contracts, tool registry,
  tracing) rather than on each other's implementation details or vendor SDK internals.

Rationale: Domain-oriented boundaries keep each business capability cohesive and
independently testable, prevent a shared tools file from becoming a monolith, and make
cross-domain dependencies explicit and typed.

## Technology Stack and Delivery Constraints

- **Runtime**: Python >= 3.12, as declared by `requires-python` in `pyproject.toml`.
- **Dependency and build tooling**: `uv` is the only supported workflow. Dependency changes
  MUST go through `uv sync`; builds MUST use `uv build`. Manually created virtual
  environments, direct `pip install`, or mixed package managers are prohibited.
- **Manifest**: `pyproject.toml` is the single source of dependency truth, and `uv.lock`
  MUST be kept in sync with it.
- **Core dependencies**: `langchain` >= 1.7.0, `langchain-gemini` >= 0.1.1,
  `langchain-openai` >= 1.8.11, `langfuse` >= 5.3.0, `pydantic` >= 2.14.4,
  `python-dotenv` >= 1.2.4.
- **Command-line entry point**: The project entry point is `test = "test:main"` in
  `pyproject.toml`; `main` MUST remain the callable entry, and scripts MUST preserve this
  convention.

## Development Workflow and Quality Gates

- **Static checks**: All new or modified code MUST pass the project's configured static
  checks. The current baseline is Pyright configured by `pyrightconfig.json`; any additional
  linter or type checker added to the toolchain MUST be satisfied before merge.
- **Unit tests**: Core logic, especially Agent orchestration and tool functions, MUST have
  corresponding unit tests. Tests MUST NOT depend on live model APIs or live Langfuse
  services.
- **Compliance review**: Every change review MUST verify adherence to the Core Principles.
  Any violation or intentional exception MUST be documented and justified in the change
  description.
- **Complexity discipline**: New abstractions and dependencies MUST be justified by a
  concrete requirement; prefer extending existing layers under `src/llm` before introducing
  parallel stacks.

## Governance

- This constitution supersedes conflicting local conventions, and all contributors MUST
  comply with it.
- Amendments MUST be proposed with a written rationale, the affected principles or
  sections, and a migration note for existing code. Changes take effect once written into
  `.specify/memory/constitution.md` with an updated Sync Impact Report.
- Versioning follows semantic versioning: MAJOR for backward-incompatible principle
  removals or redefinitions, MINOR for new principles or materially expanded guidance,
  PATCH for clarifications and non-semantic refinements.
- Compliance review is required for every change; reviewers MUST flag violations of MUST
  or MUST NOT clauses. Repeated or intentional exceptions MUST be resolved by amendment
  rather than informal practice.
- The amendment date MUST be recorded in ISO format (YYYY-MM-DD) on the version line.

**Version**: 1.2.0 | **Ratified**: 2026-12-20 | **Last Amended**: 2026-12-20
