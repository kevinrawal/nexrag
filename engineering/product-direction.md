# NexRAG product direction and engineering handover

**Current checkpoint** — The maintainer approved the [0.5.0 audit](audits/0.5.0/README.md) in [PR #63](https://github.com/kevinrawal/nexrag/pull/63). Review the [proposed v1 architecture](architecture/README.md) under [issue #64](https://github.com/kevinrawal/nexrag/issues/64). The branch is `docs-64-v1-architecture`, based on `69779f0`. Use the linked PR for the current revision and CI results.

The [experiments](architecture/verification.md) check SQLite behavior only. The v1 SDK, provider qualification and end-to-end release checks remain pending. Product decisions describe intended behavior. Use the pinned audit and executable code for the current implementation.

## Product promise

A team can embed a RAG engine, supply its own data, models and infrastructure, and understand how each answer was produced. It can also use ingestion, retrieval or context preparation independently. The host owns identities, business policy and infrastructure choices. NexRAG enforces the configured data boundaries throughout its managed operations.

## Decisions from discovery

| Area | Direction |
|---|---|
| 1. Distribution | Deliver the Python SDK first. Design for a self-hosted HTTP service later. A managed offering remains optional. The SDK must work without a vendor account or mandatory telemetry. |
| 2. Parsing | Provide lightweight defaults, optional advanced parsers and automatic routing. Allow custom parsers and already parsed input. Preserve source, page, section and table provenance when available. |
| 3. Document lifecycle | Support caller-driven ingestion and optional synchronization. Make update, delete, replay, metadata changes, recovery and embedding migration explicit. Introduce connectors incrementally. |
| 4. Composition | Offer simple SDK calls, independent pipelines and reusable components. An agent can request authorized evidence without a generation model. General chat orchestration stays outside the engine. |
| 5. Security | Support public and protected use. Accept trusted host context. Support built-in and external policies with shared, collection-level or dedicated storage boundaries. Prioritize shared and collection-level isolation. Protect writes, reads, state, outbound processing and telemetry. |
| 6. Optimization | Start with manual settings, measured presets and explainable deterministic choices. Add adaptive execution and evaluation-driven optimization later. Respect budgets, policies and overrides. |
| 7. Developer experience | Provide basic credential-free local retrieval, optional extras, one Python and YAML configuration model, validation, diagnostics and a CLI. Avoid silent large downloads and external calls. |
| 8. Observability | Integrate with host tracing, structured logs and metrics. Make cost, provenance and failures inspectable. Default to operational metadata. Content capture requires explicit consent and appropriate redaction. |
| 9. Reliability | Own deadlines, cancellation, bounded concurrency, recovery and explicit failure outcomes. Support only approved fallback routes. Respect application-owned controls and prevent stacked retries. |
| 10. Quality | Provide offline evaluations, configuration comparisons, CI regression gates, reproducible public benchmarks and optional bounded production sampling. Separate invalid measurements from quality scores. |
| 11. Redesign | A complete architectural redesign is authorized after review. Preserve history and independently useful tests. No 0.x compatibility constraint. Start stable API and deprecation commitments at 1.0. |
| 12. Ecosystem | Select official providers by utility, portability, maintenance cost and tested guarantees. Separate official, experimental, community and custom integrations. Individual consumer stacks are examples only. |
| 13. Integration | Mix injected clients with declarative configuration. Close owned clients and leave host-managed clients available. Make ownership explicit for workers, connection pools and observers. |
| 14. Retrieval architectures | Compose basic, hybrid and advanced workflows from reusable stages. Leave extension points for multi-hop, graph, structured, federated and multimodal retrieval. |
| 15. Web | Keep the public site, versioned interactive documentation and separate installable Studio in this repository. Use safe public examples and keep private workloads local. Framework and folder selections remain open. |
| 16. Licensing | Keep v1 open source under Apache 2.0 including Studio and production capabilities. Revisit commercial services after adoption. |
| 17. Releases | Progress from alphas to beta, release candidate and stable. Aim for the SDK, a useful integration set, CLI, evaluation, production safeguards, website, documentation and an initial functional Studio in v1. Defer specialized strategies, HTTP service and hosted offerings. |
| 18. Engineering | Set feature-based sprint goals, typed contracts, explicit limitations and behavioral tests. Target at least 90% core coverage. Maintain GitHub tickets, decision records, PRs, reviewed evidence and releases. |

## Working agreement

- Keep project knowledge in GitHub. Capture the approved architecture and rationale in decision records, then connect goals to tickets, pull requests, milestones and release notes. Keep confidential data and credentials out of public artifacts.
- Each ticket should state the problem, expected outcome, dependencies, acceptance tests and limitations. Label priorities by consequence. Use topic branches and descriptive conventional commits. Preserve the original code history.
- Separate implementation, verification and independent technical review. Resolve findings and satisfy repository checks. A second technical review does not confer GitHub approval rights.
- End each sprint with a working demo, code and design walkthrough, test and benchmark evidence, resolved review findings and known limitations. Keep changes reviewable through pull requests. Wait for maintainer acceptance before progressing. Publishing requires explicit maintainer authorization.
- At handover, record the active issue, branch, revision, completed checks, unresolved risks and next decision. A fresh IDE session can resume by opening this file, following the linked review ticket and checking the current branch and PR state.

## Pending decisions

Review the proposed revision and policy contracts first. Once approved, agree on the first supported provider matrix, measurable quality and performance thresholds, and the smallest publishable alpha. Resolve open engineering questions through focused experiments. The example APIs and proposed release contents from discovery remain subject to that review.
