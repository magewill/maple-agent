<!--
Sync Impact Report
- Version change: 1.4.1 -> 1.5.0
- Rationale: MINOR bump. Removes the application/demo entry layer, console script,
  and example business tools from the base framework so `maple` is a pure library
  namespace (`maple.llm`, `maple.rag`). Core capability contracts and OOP-first /
  curated-facade rules are unchanged; the framework now explicitly forbids shipping
  business scenario code or CLI entry points.
- Modified principles:
  VII. Domain-Oriented Module Organization (business domain modules belong to
       consuming projects; framework MUST NOT ship business modules)
  VIII. LangChain-Ecosystem Business Base Framework (namespace root replaces the
        entry layer; repository MUST NOT ship demo/business scenarios or CLI entry)
  XI. Runtime, Context, and Safety Discipline (library-only logging rule; consumer
      applications own final user-facing printing)
- Modified sections:
  Technology Stack and Delivery Constraints (removed CLI entry point requirement;
  pure library distribution)
  Development Workflow and Quality Gates (release sync no longer requires an entry
  point declaration)
- Added principles: none
- Removed principles: none
- Added sections: none
- Removed sections: none
- Migration note: framework 0.3.0 removes `maple.main`, the `maple` console command,
  and example business tools (`weather`, `order`, `after_sales`); consuming projects
  define their own tools and inject them via `declare_tool` / `ToolRegistry` /
  `AgentService`.
- Follow-up TODOs: none (amendment date set to 2026-12-22)
-->

# Maple Agent Framework Constitution

> This file is the single source of truth for project rules and supersedes conflicting
> local conventions. `README.md`, `docs/`, `AGENTS.md`, and tool rules may refine it
> but MUST NOT contradict it or create a second rule source. All contributors MUST
> comply.

## Core Principles

### I. LangChain v1 Agent Standard (NON-NEGOTIABLE)

The project runs on Python >= 3.12 and LangChain >= 1.7.0.

- Every Agent MUST be created through `create_agent` imported from `langchain.agents`.
- Agent construction and execution MUST be centralized in the Agent domain module
  (`src/maple/llm/agent.py`). Business and feature modules MUST NOT call `create_agent` directly
  or implement their own tool-calling loops.
- The system prompt MUST be passed via the `system_prompt` parameter of `create_agent`.
- Legacy v0.x `createReactAgent`, the v0.x `prompt` parameter, and other non-v1 Agent
  construction APIs MUST NOT be used in any new or modified code.
- Model providers MUST be accessed through `langchain-gemini` and `langchain-openai`.
- Model selection MUST be centralized in a single configuration/factory layer. Business and
  feature modules MUST NOT instantiate vendor clients directly or hardcode model names
  and endpoints.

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
- All tracing MUST flow through the project's tracing abstraction layer (currently
  `src/maple/llm/tracing.py`: `trace`, `build_callbacks`, `flush_tracing`) rather than scattering
  direct Langfuse SDK calls across capabilities or business logic.
- Short-lived processes MUST call `flush_tracing()` before exit so buffered traces are not
  lost.
- When Langfuse credentials are absent, tracing MUST degrade to a no-op without breaking
  the primary workflow; capability APIs MUST remain usable without a configured tracing
  backend or `.env`.

Rationale: Complete traces are required for debugging and evaluation of agent behavior;
centralizing reporting keeps instrumentation consistent and swappable.

### IV. Environment-Driven Configuration and Secrets Hygiene

- All API keys and environment-dependent configuration MUST be loaded from environment
  variables via `python-dotenv`.
- Secrets MUST NOT be hardcoded in source code, notebooks, tests, or committed files.
- `.env` MUST remain ignored by version control; repositories MUST NOT require a local
  `.env` to pass static checks or unit tests.
- Missing required environment variables or configuration MUST fail fast with a clear
  error that names the missing variable or key.
- Configuration keys and environment variables MUST be registered in the owning
  capability's developer handbook (see Principle XII).
- New cross-cutting or global feature switches MUST default to disabled and document how
  to enable and disable them; existing switches MUST keep their released defaults.
- Only degradation explicitly designed by this constitution or a capability contract may
  proceed silently (tracing is covered by Principle III); missing required dependencies
  or unsupported capabilities MUST fail fast with a typed domain error (Principle X).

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

- **OOP-first design preference**: New source code MUST prefer object-oriented design
  over procedural code: cohesive classes that encapsulate state and behavior, explicit
  constructors, and small typed public methods. Services, orchestrators, adapters,
  registries, and stores MUST be modeled as classes with explicit collaboration contracts
  (Protocol/ABC, settings, registry, client) rather than as collections of free functions
  operating on shared module state. Domain logic that holds state or coordinates
  collaborators MUST likewise live in cohesive classes; stateless domain operations may
  remain functions.
- Classes MUST receive collaborators through constructor injection or explicit method
  parameters and MUST NOT internally construct injectable dependencies or read hidden
  module-level mutable globals (see Principle XI). Inheritance MUST be used for genuine
  subtype/polymorphism contracts (for example `RagBackend` implementers), not for code
  reuse without an is-a relationship; composition is preferred otherwise.
- Module-level functions are allowed only for pure stateless operations, thin
  construction/loading entry points such as `create_*` / `load_*` / `require_env`,
  framework-required callbacks or tool functions (for example LangChain `@tool`
  functions), and public functional contracts already declared by a capability. New
  "function bag" modules that group unrelated stateless helpers without a cohesive class
  MUST NOT be added.
- Existing functional public contracts MUST NOT be wrapped in classes or rewritten solely
  to satisfy the OOP preference; such refactors MUST preserve observable behavior and
  public contracts (Principle IX) and MUST avoid single-use wrapper classes or extra
  indirection (Principle VIII).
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
concerns become tightly coupled and hard to evolve. OOP-first design keeps state
encapsulated and dependencies explicit; it is a default for new code, not a mandate to
rewrite existing contracts solely for style.

### VII. Domain-Oriented Module Organization

- Source code MUST be organized by business domain and functional domain. A single file
  MUST NOT mix tools, data contracts, or logic from multiple unrelated business domains.
- Each consumer-project business domain MUST own a dedicated module or package that
  keeps its data contracts, tool definitions, and domain data access/logic together;
  the framework repository itself MUST NOT ship business domain modules or example
  scenario tools.
- Adding a new business domain MUST add a new domain module and register/export it through
  the domain package aggregator; it MUST NOT append the new domain to an existing domain
  module or recreate a multi-domain `tools.py`.
- Cross-domain calls MUST go through the providing domain's public typed functions or
  contracts. Modules MUST NOT read another domain's private (`_`-prefixed) state or
  duplicate another domain's models/data.
- Package `__init__.py` files own the minimal curated facade and MUST NOT contain
  business logic. Only explicit imports of primary public entry points listed in `__all__`
  may be re-exported; detail symbols MUST be imported from the owning submodule (for
  example `from maple.rag.errors import RagError`, `from maple.llm.contracts import ChatRequest`).
- A package initializer MUST NOT become an export warehouse: blanket `from .x import *`,
  dynamically computed `__all__`, and re-exporting every class, error, constant, event,
  or helper in the package are prohibited. Keep each package `__init__.py` to a curated
  facade of at most about 20 exported names; packages needing a wider public surface MUST
  keep the additional symbols available only from their owning submodules (existing
  oversized facades are tracked in Known Deviations D-7).
- Functional domains MUST likewise be split into dedicated modules: Agent orchestration
  (`src/maple/llm/agent.py`), base chat/structured invocation (`src/maple/llm/client.py`), message
  conversion and trace serialization (`src/maple/llm/messages.py`), tool registration/execution
  (`src/maple/llm/tools/registry.py`), configuration (`src/maple/llm/config.py`,
  `src/maple/llm/factory.py`), and tracing (`src/maple/llm/tracing.py`).
- Domain modules MUST depend on shared abstractions (Pydantic contracts, tool registry,
  tracing) rather than on each other's implementation details or vendor SDK internals.

Rationale: Domain-oriented boundaries keep each business capability cohesive and
independently testable, prevent a shared tools file from becoming a monolith, and make
cross-domain dependencies explicit and typed. A minimal `__init__.py` facade keeps package
entry points readable and avoids a maintenance-heavy export list that must change for every
new symbol.

### VIII. LangChain-Ecosystem Business Base Framework (NON-NEGOTIABLE)

The repository is a reusable **business base framework** built on the LangChain ecosystem
(`langchain`, `langchain-core`, `langgraph`, provider packages, `langfuse`), not a
single-scenario application. Capabilities are delivered as independent, composable
packages that business projects consume selectively.

- Framework capabilities MUST be organized as capability packages under `src/` (currently
  `src/maple/llm` for model/agent/tool orchestration and `src/maple/rag` for retrieval
  backends; `src/maple` is the shared namespace root only). Each capability package MUST
  be independently importable, testable, and replaceable without importing another
  capability's private internals.
- Capability packages MUST follow the same internal layering: domain contracts, errors,
  and settings first (`contracts.py`, `errors.py`, `config.py`); then protocols or
  abstract interfaces (`backend.py`, `embedding.py`); then concrete adapters or
  implementations in a dedicated subpackage (`backends/`, `tools/`); then orchestration
  services (`service.py`, `agent.py`); then registry and factory wiring (`registry.py`,
  `factory.py`). The namespace root (`src/maple/__init__.py`) MUST remain a lightweight
  package marker and MUST NOT contain reusable capability or business logic.
- Dependency direction MUST point from orchestration and adapters toward abstractions and
  shared contracts. Core contracts, errors, and protocols MUST NOT import adapters or
  vendor SDKs. Capabilities MUST NOT import another capability's private
  (`_`-prefixed) state; cross-capability use MUST go through the provider's public typed
  exports or a shared abstraction such as `src/maple/llm/tracing.py`.
- Every replaceable capability MUST ship the same plug-in contract set: typed Pydantic
  contracts, typed error hierarchy, settings/config loader, protocol/interface, registry
  plus construction factory, reference implementation, reusable conformance checks, and a
  developer handbook. Adding a new adapter MUST require only implementing the protocol,
  registering it, and passing the shared conformance suite -- never changing callers,
  contracts, or other adapters (see Principle VII).
- Optional backend dependencies MUST be optional in `pyproject.toml` (extras) and imported
  lazily inside the adapter loader; importing a capability package or using another active
  adapter MUST NOT fail when an inactive adapter's dependency is absent. Missing optional
  dependencies MUST surface as typed configuration/missing-dependency errors that name the
  dependency, never as an import crash or a silent fallback.
- Each capability MUST expose one public facade through its package `__init__.py` and
  `__all__`; the facade MUST stay minimal and curated per Principle VII, with the full
  public API remaining in owning submodules (for example `maple.llm.contracts`, `maple.llm.errors`,
  `maple.rag.backends.memory`), and package initializers MUST NOT import optional adapters
  eagerly. There MUST be exactly one mechanism per capability (one agent orchestration
  path, one tool registry, one retrieval contract); parallel stacks or duplicate
  abstractions MUST NOT be introduced.
- The framework MUST reuse LangChain ecosystem building blocks instead of reimplementing
  them: Agent construction, messages, tools, callbacks, and model abstractions come from
  LangChain/LangGraph; tracing follows Principles III and XI. Domain contracts that
  intentionally decouple from a vendor (for example `RagBackend`) MUST adapt at the
  adapter boundary and MUST NOT leak vendor SDK types into business callers.
- Vendor clients for capabilities other than model providers (for example retrieval
  backends) MUST be constructed only inside adapter modules. Business and orchestration
  modules MUST NOT instantiate vendor clients.
- The framework repository MUST NOT ship demo or business-scenario code, business
  domain tools, or CLI entry points (for example weather, order, or after-sales tools);
  consuming projects define business tools and inject them through `ToolRegistry` /
  `AgentService`. Business scenarios MUST NOT shape or contaminate core contracts,
  registries, or configuration defaults.
- YAGNI and extraction threshold: new abstractions, extension points, configuration
  switches, caches, and registration/reflection layers MUST be justified by a concrete
  current requirement; extract a new abstraction only when the logic is reused in two or
  more places or materially reduces complexity, and prefer extending existing layers
  under `src/` before introducing a new abstraction or parallel stack. Single-use
  abstractions and unused public APIs MUST NOT be added.
- Capability parity: wrappers over LangChain components or external services MUST cover
  the core capabilities of the wrapped component; capabilities intentionally not supported
  MUST be recorded in the owning capability's handbook as a
  `Capability | Reason | Alternative` table. Declared support MUST be implemented; a
  provider, option, or capability that cannot be implemented MUST be rejected early with
  a clear typed error and listed in that table.

Rationale: A base framework is consumed by multiple business projects; capability
isolation, uniform plug-in contracts, lazy optional dependencies, and LangChain-native
abstractions let teams add or swap capabilities without breaking callers or duplicating
orchestration logic.

### IX. Stable Public Contracts and Evolution

- Public contracts include: symbols exported through `__init__.py`/`__all__`; Pydantic
  model field names, types, defaults, and validators; public function/method signatures;
  tool names, descriptions, and input schemas; environment variable and configuration key
  names; error class hierarchy and `ErrorCategory`/`retryable` semantics; trace names and
  attributes; and protocol method obligations.
- Changes that alter public contract defaults or behavior MUST be deliberate. Cleanup or
  unification refactors MUST NOT change observable behavior or code organization. Before
  rewriting existing logic, list the old observable behavior (return shape, order, and
  values; raised exceptions and triggers; side effects on inputs, state, and shared
  caches; caller impact) and prove equivalence item by item. If any item cannot be
  preserved, the change is not a refactor and MUST be justified as a breaking change or
  feature removal.
- MUST NOT delete or weaken validation, sanitization, redaction, boundary checks,
  prompt-injection or tool guards, capability negotiation, or fail-fast checks under the
  name of simplification or to make tests pass; removing any of them requires separate
  justification with a threat model and replacement protection.
- MUST NOT add parallel synonymous APIs to avoid existing method semantics; fix the
  caller or change the upstream contract with an equivalence proof.
- Before changing dispatch, enum, or type-based branching, enumerate all implementations
  and their actual returns; do not assume behavior from names or conventions.
- Configuration keys and environment variable names MUST NOT be renamed or have their
  semantics changed silently; keep the old key and document a migration path. Historical
  layout and naming (`src/maple/llm`, `src/maple/rag`, `src/maple`, module names) MUST NOT be
  "corrected" casually.
- Prefer additive changes. Breaking changes MUST be explicitly declared with a semantic
  version bump, migration note, impacted capabilities/adapters, and compatibility
  strategy. Deprecated public APIs MUST emit a deprecation warning, name the replacement,
  and remain available for at least one MINOR release before removal.
- Contract changes MUST be reflected in the owning specification contract document
  (`specs/<feature>/contracts/`) when one exists.

Rationale: Downstream projects import the framework as a dependency, so every public
export is a cross-project contract; explicit evolution rules prevent silent breakage and
preserve trust in upgrades.

### X. Unified Error and Result Semantics

- Every capability domain MUST define one error base class in its `errors.py` with
  machine-readable category and retryability metadata (following `RagError`,
  `ErrorCategory`, and `retryable`), plus typed subclasses for distinct failure classes.
  Domain and runtime failures MUST raise typed capability errors; bare `Exception`,
  `ValueError`, `RuntimeError`, and vendor SDK exceptions MUST NOT cross public boundaries
  as the error contract. Pydantic `ValidationError` raised by declared contract models on
  invalid input is part of the validation contract and is acceptable when documented.
  Existing `src/maple/llm` usage is registered as Known Deviation D-1.
- Failures MUST NOT be disguised as `None`, `False`, empty collections, or empty results;
  legal empty or not-found outcomes MUST be distinguishable from operation failure. Batch
  operations MUST return per-item success/failure with stable IDs and reasons; partial
  failure MUST NOT be reported as full success.
- Adapter boundaries MUST translate third-party and SDK exceptions into domain errors,
  preserve the original cause with `raise ... from exc`, and include safe context
  (operation, backend/adapter id, entity id) without exposing stack traces to users,
  secrets, or other sensitive payloads (see Principle XI).
- Tool execution failures exposed to the Agent loop MUST be converted into structured
  `ToolResult(is_error=True ...)` results by the tool-execution layer; orchestration and
  platform failures MUST propagate as typed errors. Tool error text MUST be sanitized
  per Principle XI, including internal paths.
- External-facing entry points (CLI, and future HTTP/SSE/MCP adapters) MUST reuse the
  framework's typed response and error contracts with a single response envelope per
  protocol; adapters MUST NOT hand-build ad-hoc error payloads. Library layers MUST NOT
  depend on transport-specific response models.
- Error categories and codes, and their transport mapping when a transport layer is
  introduced, MUST be declared in enums or constants and documented; magic strings and
  numbers MUST NOT be scattered across modules.
- Retrieved documents, tool outputs, and model outputs are untrusted data: they MUST be
  treated as data and never executed as instructions or code. Validation and permission
  checks MUST happen before side effects; no `eval`, `exec`, unsafe deserialization, or
  shell invocation with untrusted input.

Rationale: A single typed error and result vocabulary lets callers and agents handle
failures predictably, prevents silent data corruption from swallowed errors, and keeps
sensitive information out of errors and traces.

### XI. Runtime, Context, and Safety Discipline

- Request, trace, and tenant context MUST be passed explicitly or through `contextvars`
  and reset in `finally`; hidden mutable module-level globals MUST NOT be used for request
  state. Shared registries and services MUST be immutable or thread-safe and injected
  explicitly.
- External calls (model, embedding, retrieval backend, Langfuse auth) MUST configure
  explicit timeouts wherever the underlying client supports it; where it does not, the
  limitation MUST be documented. Retries, when introduced, MUST be bounded, configurable,
  and driven by typed `retryable` metadata. Agent/tool loops MUST remain bounded (existing
  `max_iterations`/`recursion_limit`). Unbounded loops, queues, and background work MUST
  NOT be introduced.
- Async code MUST NOT call blocking network, file, or CPU-heavy operations directly on
  the event loop; use native async clients or `asyncio.to_thread`/executor. Every
  background task MUST be awaited or tracked and cancelled or cleaned up on shutdown; no
  fire-and-forget tasks.
- Resources (clients, HTTP sessions, observers, file handles) MUST have explicit
  close/flush paths in `finally` or context managers. Failure paths MUST release
  resources too.
- Observability: every capability operation MUST record safe metadata through the tracing
  abstraction in Principle III -- operation name, capability/backend id, status or error
  category, latency, and counts where available -- making success, failure, retry,
  degrade, and discard observable.
- Logs, errors, traces, and tool outputs MUST NOT include API keys, tokens, passwords,
  full connection strings, complete PII, raw document content, raw private query text, or
  vectors unless explicitly required and redacted; use safe identifiers and counts
  instead. Logging MUST use the standard `logging` module; framework modules MUST NOT
  `print` (only consuming applications may print final user-facing output).

Rationale: Frameworks carry concurrency, async I/O, external services, and trace
propagation; explicit context, bounded resources, safe telemetry, and untrusted-content
handling keep runtime behavior predictable and safe.

### XII. Naming, Documentation, and Repository Stability (NON-NEGOTIABLE)

- Python identifiers MUST follow PEP 8: `snake_case` modules, functions, and variables;
  `PascalCase` classes; `UPPER_SNAKE_CASE` constants. Private names use a single leading
  `_` and MUST NOT be imported across module or package boundaries. Public contract names
  MUST follow the existing suffix conventions:

| Role | Naming rule | Existing example |
| --- | --- | --- |
| Settings | `*Settings` (Pydantic) + `load_*_settings` / `require_env` | `LLMSettings`, `RagSettings` |
| Data contracts | `*Request` / `*Response` / `*Result` / `*Report` / `*Record` / `*Info` / `*Capabilities` | `RetrievalRequest`, `BatchWriteReport` |
| Tool contracts | `*Input` / `*Output` | `OrderInput`, `OrderOutput` |
| Abstractions | Protocol/ABC named by role: `*Backend`, `*Embedder` | `RagBackend`, `Embedder` |
| Orchestration | `*Service` | `RagService` |
| Registration/construction | `*Registry`, `create_*`, `load_*` | `BackendRegistry`, `create_backend` |
| Errors | `*Error` + `ErrorCategory` | `RagError`, `ErrorCategory` |

- Dumping-ground modules (`utils.py`, `helpers.py`, `common.py`) MUST NOT be created;
  shared logic belongs to a domain module with one responsibility. Types and functions
  with generic `Util`/`Helper` names MUST NOT be added.
- Docstrings: public modules, classes, and functions MUST document responsibility,
  boundary conditions, and raised error conditions; comments that merely restate
  signatures MUST be removed; extension points and protocols MUST document implementer
  obligations (minimum behavior contract).
- Documentation delivery: a new or materially expanded public capability MUST deliver or
  update its developer handbook under `docs/<capability>开发手册.md` covering usage,
  public API, the environment/config key table (name, default, required, failure
  behavior), capability boundaries, the unsupported-capabilities table, and
  verification/quickstart notes. `README.md` capability/dependency/entry-point sections
  and the `docs` index MUST be synced in the same change. Documentation MUST NOT describe
  unimplemented behavior; stale links and outdated entry points MUST be corrected when
  touched.
- Repository skeleton stability: the top-level layout is fixed -- `src/`, `tests/`,
  `docs/`, `specs/`, `.specify/`, `.codebuddy/`, `pyproject.toml`, `uv.lock`,
  `pyrightconfig.json`, `ruff.toml`, `README.md`, `.gitignore`, `.python-version`. New
  top-level directories or files, parallel source roots, or relocation of existing
  packages MUST NOT be introduced for cleanliness, preference, or upstream alignment;
  experimental artifacts MUST NOT remain at the repository root. Tests live under
  `tests/` mirroring source capability modules (`tests/conftest.py`,
  `tests/test_<capability>_*.py`). `specs/<feature>/` MUST follow the project spec-layout
  rules.
- Changing directory structure or module layout (add, rename, move, split, merge, or
  delete top-level entries or capability packages) MUST satisfy all of: (1) necessity
  proof in the change record -- current problem, consequence of not changing, affected
  imports/consumers/docs, migration and rollback plan; (2) synchronized updates to
  `pyproject.toml` packaging/imports, docs, README, tests, and affected `specs/`;
  (3) a statement of impact on downstream users importing the framework. Missing any
  item makes the change unmergeable.
- Dependency or tooling upgrades are not a refactor license: after upgrading Python,
  LangChain, Langfuse, or other dependencies, keep existing structure, package names,
  and behavior whenever requirements are still met; only touch compile/runtime failures,
  officially deprecated or removed APIs, security fixes, and incompatible contracts with
  minimal, traceable changes.

Rationale: Predictable naming and stable directories are part of the user-visible
contract; documented capabilities and synchronized docs keep the framework maintainable
for the whole team, and a strict structure-change gate prevents churn that breaks
downstream imports and tooling.

## Technology Stack and Delivery Constraints

- **Runtime**: Python >= 3.12, as declared by `requires-python` in `pyproject.toml`
  (`.python-version` currently pins 3.12).
- **Dependency and build tooling**: `uv` is the only supported workflow. Dependency changes
  MUST go through `uv sync`; builds MUST use `uv build`. Manually created virtual
  environments, direct `pip install`, or mixed package managers are prohibited.
- **Manifest**: `pyproject.toml` is the single source of dependency truth, and `uv.lock`
  MUST be kept in sync with it.
- **Core dependencies**: `langchain` >= 1.7.0, `langchain-gemini` >= 0.1.1,
  `langchain-openai` >= 1.8.11, `langgraph` >= 1.3.5, `langfuse` >= 5.3.0,
  `pydantic` >= 2.14.4, `python-dotenv` >= 1.2.4.
- **Development dependencies**: `pytest` >= 9.2.0 and `pyright` >= 1.1.414 are declared
  in the `dev` dependency group; static configuration lives in `pyrightconfig.json` and
  `ruff.toml`.
- **Distribution**: The framework is a pure Python library distribution; `pyproject.toml`
  MUST NOT declare console script entry points, and the repository MUST NOT ship an
  application entry layer or demo CLI.

## Additional Constraints (LangChain Ecosystem and Dependency Governance)

1. **Baseline versions**: Python 3.12+, LangChain >= 1.7.0, LangGraph >= 1.3.5,
   Langfuse >= 5.3.0, Pydantic >= 2.14.4; major baseline versions MUST NOT be downgraded
   without a constitution amendment.
2. **Dependency single source**: Runtime, optional, and development dependencies MUST be
   declared only in `pyproject.toml` and locked in `uv.lock`; capability optional-isolation
   rules are defined in Principle VIII.
3. **New or upgraded dependency justification**: Every new or upgraded third-party
   dependency MUST state its purpose, overlap with existing dependencies or the LangChain
   ecosystem, size and transitive footprint, and why existing wrappers are insufficient.
   Prefer official LangChain, LangGraph, and Langfuse packages and existing abstractions;
   do not wrap a vendor SDK directly when an official LangChain integration exists.
4. **Provider capability parity**: Providers MUST satisfy the capability-parity rule of
   Principle VIII; half-wired providers MUST NOT remain accepted by configuration (see
   Known Deviation D-2).
5. **Security bottom line**: Tool inputs MUST be validated with Pydantic before side
   effects, and side-effecting tools MUST enforce least privilege and explicit allowlists.
   Guardrail preservation and untrusted-content handling are governed by Principles IX
   and X.
6. **Dependency security and licensing**: New or upgraded dependencies MUST be checked for
   known high or critical CVEs and MUST have a license compatible with the project's
   Apache-2.0 license; the conclusion MUST be recorded in the change description. Unknown
   or unmaintained dependencies MUST NOT be introduced.
7. **Evidence coverage boundary**: Any statement that something is "verified", "passed",
   or "fully fixed" MUST state the coverage boundary -- list uncovered implementations,
   branches, or inputs, or explain why coverage is exhaustive. Conclusions inferred from
   sampling a few cases MUST be written as an unverified-items list instead of a confirmed
   claim. This applies to conditional dispatch, error-category mapping, configuration key
   lists, capability matrices, conformance results, and directory consistency.
8. **Empirical verification of third-party semantics**: Behavior of LangChain, LangGraph,
   Langfuse, provider packages, and vector database SDKs MUST be confirmed with a minimal
   runnable example or test before relying on it; do not assume behavior from class or
   function names, framework conventions, or memory. Typical traps include `create_agent`
   parameter names, message content blocks (string vs list), structured-output support per
   provider, callback lifecycle, timeout/retry defaults, and filter semantics of vector
   stores. Record the finding in research notes or the change description.

## Development Workflow and Quality Gates

- **Static checks**: All new or modified code MUST pass the project's configured static
  checks. The current baseline is Pyright configured by `pyrightconfig.json` (run via
  `uv run pyright`); `ruff.toml` is authoritative if Ruff linting is run. Adding another
  linter or type checker to the toolchain MUST be satisfied before merge. Configuration
  MUST NOT be weakened or deleted to bypass findings.
- **Type discipline**: Public functions, methods, and contracts MUST have complete type
  annotations. `Any` MUST be confined to explicit external boundaries (SDKs, JSON payloads,
  LangChain runtime values) and narrowed immediately; `# type: ignore` MUST be narrow and
  justified with a reason.
- **Unit tests**: Core logic, especially Agent orchestration, tool functions, retrieval
  backends, configuration, and negotiation, MUST have corresponding unit tests under
  `tests/` (`tests/conftest.py` plus `tests/test_<capability>_*.py`). Tests MUST NOT depend
  on live model APIs, live Langfuse services, external databases, network access, or a
  local `.env`; use fake models, fake callbacks, and in-memory backends. Tests that require
  an external service or optional dependency MUST skip gracefully with a clear reason when
  that environment is absent. Every new retrieval or capability adapter MUST pass the
  shared contract conformance suite.
- **Regression and assertion integrity**: Bug fixes MUST include a regression test that
  fails on the old code and passes on the new code. Tests MUST NOT back up a changed
  implementation: changing an implementation and its assertions in the same batch is
  prohibited unless each assertion change is justified as a test bug with evidence from
  the old contract, documentation, or callers. Key assertions MUST be falsifiable -- it
  must be possible to state the typical defect that would make the assertion fail; substring
  containment checks MUST NOT be the sole guard for mutually exclusive behavior, ordering,
  or dispatch. After any implementation change, ALL existing tests MUST be rerun, not only
  the new ones.
- **Real execution path validation**: For changes involving configuration assembly,
  factory/registry loading, tracing callbacks, async behavior, or Agent/tool loops, unit
  tests alone are insufficient; at least one validation through the real execution path
  (with a fake model or in-memory backend where live services are prohibited) MUST be run
  and its command and result recorded. Public contract changes MUST cover validation,
  serialization/deserialization, and compatibility of core fields.
- **Compliance review**: Every change MUST pass the independent review procedure in
  Governance before merge. Any violation or intentional exception MUST be documented and
  justified in the change description or CR.
- **Complexity discipline**: Reviewers MUST verify every new abstraction, extension
  point, dependency, and public API against the YAGNI and extraction threshold of
  Principle VIII before merge.
- **Change records and commits**: Commit messages MUST follow
  `type(scope): summary` with types `feat`, `fix`, `docs`, `refactor`, `test`, `chore`.
  Changes under the spec workflow MUST follow the project spec-layout rules. Change
  descriptions MUST state motivation, affected capabilities,
  contract/configuration/dependency impact, local verification commands and results, and
  compatibility or migration strategy.
- **Pre-submit checklist**:
  - Static checks and all test gates above pass (affected and full suite, regression and
    assertion integrity, real execution path validation);
  - `git diff --stat` matches the intended scope; no stray edits, debug leftovers, or
    experimental files;
  - Public contracts, configuration keys, and error semantics are compatible, or a
    breaking change is declared with migration notes (Principle IX);
  - Developer handbook, README, and configuration key tables are synchronized
    (Principle XII);
  - No secrets, credentials, `.env` content, or debug prints (Principles IV and XI); no
    `.full.md` files; spec artifacts pass the spec-layout self-check.
- **Versioning and release**: The framework version follows semantic versioning -- MAJOR
  for breaking changes, MINOR for new capabilities, PATCH for fixes. Deprecated APIs MUST
  emit a deprecation warning with a replacement and removal plan, and remain for at least
  one MINOR cycle. Releases MUST synchronize `README.md` capability tables and the docs
  index.
- **CI gate**: Once CI is configured, it MUST run checks equivalent to the static checks
  and test gates above; CI configuration and parameters MUST NOT drift from the current
  toolchain, and failing changes MUST NOT merge.

## Known Deviations

当前无登记的已知偏差；曾登记的 D-1 至 D-7 均已随 0.2.0 命名空间迁移、精简 facade 与既有修复收敛。

## Governance

- Rules MUST be amended only in this file, with a written rationale, the affected
  principles or sections, a migration note for existing code, and an updated Sync Impact
  Report at the top of this file. Amendment procedure: motivation -> impact analysis
  (capabilities, public contracts, adapters, downstream compatibility, repository
  structure) -> update this file and related docs/specs -> record in the change
  description or CR.
- Versioning follows semantic versioning: MAJOR for backward-incompatible principle
  removals or redefinitions, MINOR for new principles or sections or materially expanded
  guidance, PATCH for clarifications and non-semantic refinements. The amendment date MUST
  be recorded in ISO format (YYYY-MM-DD) on the version line.
- Compliance review is the independent review procedure for every change; reviewers MUST
  flag violations of MUST or MUST NOT clauses. Reviews MUST independently verify evidence
  rather than accepting the implementer's summary: (1) whether implementation removed
  behavior, validation, or guardrails (check the diff and equivalence proof); (2) whether
  tests drifted to bless the change (implementation and assertions changed together, key
  assertions not falsifiable); (3) whether conclusions state their coverage boundary
  (Additional Constraints §7). Any unanswered check blocks approval.
- Responsibility rule: when existing behavior is suspect, fix the caller or change the
  upstream contract with an equivalence proof; do not weaken upstream contracts or
  rewrite downstream assertions to make the problem disappear.
- Violations without the justification required by the relevant principle or Additional
  Constraints MUST be rolled back. Repeated or intentional exceptions MUST be resolved by
  amendment rather than informal practice.

**Version**: 1.5.0 | **Ratified**: 2026-12-20 | **Last Amended**: 2026-12-22
