# NexRAG v1 roadmap

[Product direction](engineering/product-direction.md) · [Approved architecture](engineering/architecture/README.md) · [Acceptance tests](engineering/architecture/verification.md) · [GitHub milestones](https://github.com/kevinrawal/nexrag/milestones)

**Release status** — [1.0.0 is published](https://github.com/kevinrawal/nexrag/releases/tag/v1.0.0). Import `NexRAG` and `AsyncNexRAG` from `nexrag`. The milestones below record the original delivery plan and acceptance criteria. See the [developer guide](https://nexrag-docs.vercel.app/v1.html) for shipped capabilities and [After stable](#after-stable) for future directions.

## Delivery sequence

Each milestone is a candidate release boundary. Each sprint ends with a separate demo, review of evidence and limitations, and a recorded technical acceptance decision before proceeding. The first ticket in each milestone depends on the previous milestone's last sprint. Within a milestone the numbered tickets run in order. Milestone completion alone does not publish a package.

### [1.0.0a1](https://github.com/kevinrawal/nexrag/milestone/1) · Offline SDK and durable document lifecycle

| Sprint | Feature and tracking ticket | Demo |
|---|---|---|
| S01 | [#66 Search and revise documents offline](https://github.com/kevinrawal/nexrag/issues/66) | Install a base wheel offline and exercise both SDK clients without model credentials. |
| S02 | [#67 Publish durable revisions and recover interrupted writes](https://github.com/kevinrawal/nexrag/issues/67) | Open a file-backed SQLite catalog with two readers. Interrupt a replacement and restart. |
| S03 | [#68 Validate configuration and ingest structured sources](https://github.com/kevinrawal/nexrag/issues/68) | Import a mixed corpus using explicit connectors, PDF, text and an injected parser. Inspect page references. |

### [1.0.0a2](https://github.com/kevinrawal/nexrag/milestone/2) · Protected retrieval and qualified provider contracts

| Sprint | Feature and tracking ticket | Demo |
|---|---|---|
| S04 | [#69 Enforce scope, revocation and cache freshness](https://github.com/kevinrawal/nexrag/issues/69) | Revoke one of two readers with warm results and history. Keep the other reader operational. |
| S05 | [#70 Qualify shared catalogs and provider interfaces](https://github.com/kevinrawal/nexrag/issues/70) | Run separate indexing and search workers with a qualified shared backend and a read-only external service. |
| S06 | [#71 Unify dense, lexical and hybrid evidence](https://github.com/kevinrawal/nexrag/issues/71) | Run identical filtered searches across all three strategies and replace one source without changing count. |

### [1.0.0a3](https://github.com/kevinrawal/nexrag/milestone/3) · Generation, runtime safeguards and evaluation

| Sprint | Feature and tracking ticket | Demo |
|---|---|---|
| S07 | [#72 Generate grounded answers and stream safely](https://github.com/kevinrawal/nexrag/issues/72) | Show context assembly, cited answers, abstention and cancellation in both clients. |
| S08 | [#73 Bound retries and export operational signals](https://github.com/kevinrawal/nexrag/issues/73) | Simulate provider outages and a slow observer while a second request completes. |
| S09 | [#74 Compare retrieval quality and cost reproducibly](https://github.com/kevinrawal/nexrag/issues/74) | Compare two presets on a versioned, redistributable corpus and show a regression failing CI. |

### [1.0.0b1](https://github.com/kevinrawal/nexrag/milestone/4) · Feature complete SDK, documentation and Studio

| Sprint | Feature and tracking ticket | Demo |
|---|---|---|
| S10 | [#75 Ship interactive documentation and local Studio preview](https://github.com/kevinrawal/nexrag/issues/75) | Run the public sample and export a configuration. Load a private fixture locally and inspect its evidence and trace. |

### [1.0.0rc1](https://github.com/kevinrawal/nexrag/milestone/5) · Production qualification and recovery rehearsal

| Sprint | Feature and tracking ticket | Demo |
|---|---|---|
| S11 | [#76 Qualify release candidate across supported environments](https://github.com/kevinrawal/nexrag/issues/76) | Rehearse deployment, interrupted upgrade, restore and rollback with the exact built distributions. |

### [1.0.0](https://github.com/kevinrawal/nexrag/milestone/6) · Stable release and support commitments

| Sprint | Feature and tracking ticket | Demo |
|---|---|---|
| S12 | [#77 Verify stable artifacts and authorize v1 publication](https://github.com/kevinrawal/nexrag/issues/77) | Present the final release dossier and an installed-artifact onboarding demo. |

## Scope and release gates

- **Alpha 1** establishes the public Python contract and local durability. The first sprint uses a bounded in-memory scan. A separate sprint proves atomic file-backed publication. The third adds configuration, explicit ingestion sources, parsing, CLI and diagnostics. No alpha is due at the first demo.
- **Alpha 2** adds protected operation and shared providers. Attach the two-reader and external-service conformance reports before advertising support. Resolve ING-01 and ING-02 in S02–03, SDK-04 in S04, Q1–Q3 in S06, then repeat protected streaming checks in S07. Carry unresolved risks in the relevant release notes.
- **Alpha 3** completes generation, operational controls and reproducible evaluation. Preserve terminal outcomes, bound concurrency and compare configurations on the same labeled fixtures. Publish latency, cost, memory and quality measurements with the hardware, dataset, plan and provider versions. Review thresholds before promoting presets.
- **Beta** requires a complete install-to-answer walkthrough, working documentation and initial Studio functionality. Switch to the final import path and freeze public signatures only after the compatibility review. Keep earlier adapters experimental until verified.
- **RC and stable** require zero open P0s and no unresolved P1 in any advertised capability. Review the [audit checks](engineering/audits/0.5.0/verification.md), release recovery, artifact provenance and known limitations. Qualify the exact artifacts. The maintainer authorized production delivery after verification of all release gates.

## Acceptance record for every sprint

Record the implementation PR, independent findings and their resolution, focused and regression tests, demo commands, constraints and outstanding decisions in its ticket. Target at least 90% statement coverage of the core, with branch and behavioral checks alongside it. Report skipped environments and unavailable providers. A new sprint may contain smaller implementation tickets when needed. Keep existing issues linked through the [audit reconciliation](engineering/audits/0.5.0/issues.md).

## After stable

Prioritize deeper provider coverage, advanced parsing, federated, structured, graph and multimodal search using measured workloads. Explore adaptive retrieval and evaluation-driven tuning after establishing a reliable benchmark. Evaluate the standalone HTTP server separately. Hosted services and agent orchestration remain independent product decisions.
