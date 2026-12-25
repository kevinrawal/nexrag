# NexRAG v1 target architecture

**Accepted in [PR #65](https://github.com/kevinrawal/nexrag/pull/65)** · [Accepted audit](../audits/0.5.0/README.md) · [Product decisions](../product-direction.md) · [Acceptance tests](verification.md)

A developer can install one Python package and search a document without an account. A team can run ingestion and retrieval in separate processes, supply its own clients and keep control of its data. Both paths need the same answer to two questions. **Which revision is current? Who may use it for this operation?**

The current 0.5.0 package does not implement this proposal. Examples describe the contract under review. Nothing in these documents qualifies a provider for production.

## Start with three rules

1. **One engine, independent operations.** Compile a small, typed plan for each enabled operation. A lexical search requires neither embeddings nor a generator. A generated answer consumes the same authorized evidence returned by retrieval.
2. **One authority for current document state.** For indexes NexRAG manages, a transactional catalog records which immutable revision is visible. Search engines return candidates. Only current, permitted evidence can enter a result. Existing customer search services can plug in through a separate read-only contract.
3. **The application supplies identity.** The engine enforces policy before reading state, disclosing content or performing actions. Provider choices, caching, retries and custom stages must preserve those decisions.

```mermaid
flowchart TB
    H["Application or agent tool"] --> S["Python SDK"]
    C["CLI or local Studio"] --> S
    S --> R["Request scope, policy and budgets"]
    R --> W["Ingest, update, delete"]
    R --> Q["Retrieve, assemble context, answer"]
    W --> P["Parse and split"]
    P --> D["Stage evidence and indexes"]
    D --> V[("Lexical and vector indexes")]
    D --> M[("Catalog and revision pointer")]
    Q --> V
    Q --> M
    V --> E["Check scope and current revision"]
    M --> E
    E --> A["Approved evidence"]
    A --> T["Return sources"]
    A --> G["Optional context and generation"]
    G --> O["Output policy and citations"]
```

The diagram shows dependencies and data flow. The catalog publishes only after required index writes pass readiness checks. Policy, deadlines and redacted events apply to every stage, including optional evaluations. An external search service can supply evidence through the read-only path described in [ADR 02](02-revisions.md).

## Review guide

| Decision | Recommendation | Tradeoff to review |
|---|---|---|
| [01. SDK and composition](01-sdk.md) | One install, independently enabled capabilities, a typed plan per operation | Smaller public API with explicit extension boundaries |
| [02. Revision ownership](02-revisions.md) | Atomic publication in a catalog, immutable indexes, separate read-only integration | Stronger guarantees require coordination and storage |
| [03. Policy and retrieval](03-retrieval.md) | Trusted scope, typed filters and policy before disclosure | Some backends cannot support all protected workloads |
| [04. Runtime](04-runtime.md) | One async implementation with sync and async entry points | A synchronous engine owns a long-lived worker thread |
| [05. Delivery](05-delivery.md) | One repository, optional providers, independent web and Studio builds | Only tested combinations earn official support |

Read [the SQLite experiment](verification.md#sqlite-experiment) for a concrete reason to recheck permissions after a long read. See [the acceptance matrix](verification.md#production-acceptance-matrix) for the evidence needed before shipping.

## Proposed repository layout

Keep the existing root Python project while the SDK is a single distribution. Each new directory must earn its place through a working feature. Paths describe ownership and import boundaries, not a request to scaffold empty packages.

```text
pyproject.toml                 SDK build, extras, CLI entry point
src/nexrag/
  api/                         Python clients, typed requests and results
  config/                      Schema, resolution, profiles and validation
  contracts/                   Value objects, errors and provider protocols
  engine/                      Operation plans, execution and lifecycle
  ingestion/                   Acquisition, parsing, splitting and publication
  retrieval/                   Filters, retrieval, fusion, context and citation mapping
  policy/                      Authorization, content checks and disclosure rules
  evaluation/                  Dataset runs, scoring and sampled evaluation
  telemetry/                   Events, metrics and exporter bridges
  adapters/                    Local implementations and optional integrations
  cli/                         SDK-backed commands
apps/web/                      Public website, playground and documentation build
apps/studio/                   Optional local UI and its local API
docs/                          Versioned user documentation and examples after cutover
engineering/                   Decisions, audits and handover
tests/                         Unit, contract, integration, system and browser suites
benchmarks/                    Licensed fixtures, workload definitions and reports
```

**Dependency rule.** Contracts depend only on the standard library and approved core types. Domain modules import contracts. The engine composes domain stages through protocols. Adapters implement those protocols and never import the public facade. A composition root behind the SDK binds registered implementations to the validated plan. Optional vendor libraries load only for selected capabilities. CLI and Studio use the public SDK. The public website consumes exported schemas and fixtures. Check these import rules and minimal installation in CI.

## What should prove the design first

The proposed first vertical slice is a local lexical index with typed ingestion, retrieval and deletion. It must preserve duplicate passages, survive a failed replacement, honor revocation across two connections to a file-backed database, and install without network access at runtime. Run the same scenario with a simulated external index before accepting a remote provider. This is a proposed acceptance boundary for architecture review. See the [roadmap](../../ROADMAP.md) for release boundaries and sprint order.

**Accepted direction.** Keep the split between managed indexes and existing read-only retrieval systems, with a lightweight local default. Then use the six blocker tests to choose the initial provider matrix and plan feature-driven releases. Keep specialist retrieval strategies, managed hosting and a general-purpose HTTP server outside this initial design proof.
