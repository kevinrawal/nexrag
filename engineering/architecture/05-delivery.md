# ADR 05 · Provider qualification and product surfaces

**Accepted design** · [Architecture](README.md) · [Packaging and browser evidence](../audits/0.5.0/verification.md)

## Installation and support

Ship `nexrag` as a typed Python distribution. Keep parsing extensions, model clients, vector databases, telemetry exporters and Studio outside the base import path. Start with Python 3.12 as the reference interpreter. Test every advertised interpreter and platform from installed artifacts. Declare unsupported combinations explicitly. Keep Apache 2.0 license text in both wheel and source archive. Core operations, safeguards, self-hosted tools and local Studio require no payment or vendor account.

Package optional integrations as extras while they share a release cycle. A provider with conflicting dependencies or independent releases can move to a separate distribution implementing the same versioned protocols. Discover only explicitly enabled components in trusted configuration. Publish compatibility per capability, transport and mode. A working query does not establish that overwrite, streaming or shared tenancy works.

| Candidate set | Initial qualification question |
|---|---|
| Embedded SQLite and lexical retrieval | Does a fresh install work offline, and does the durable profile preserve revisions under two readers and competing writers? |
| PostgreSQL with optional pgvector | Can one transactional deployment coordinate workers and serve policy-constrained lexical and vector search? |
| Dedicated vector stores, including Qdrant or Chroma | Which can demonstrate scoped prefiltering, stable membership and a usable readiness barrier? |
| OpenAI-compatible and local model endpoints | What works for embeddings, cancellation, stream usage, retries and structured outputs in each protocol version? |
| PDF, Docling and custom parsers | Which preserve page, section, table and OCR provenance under resource limits? |
| In-process and Redis-backed state | Do authorization epochs, atomic updates, limits and deletion hold across actual workers? |
| OpenTelemetry and compatible destinations | Do traces join the host, contain safe attributes and shut down without changing global providers? |

These are evaluation candidates. Score candidates by user demand, deployment diversity, quality, operational overhead, dependency conflicts, maintenance cost and contract evidence. Keep a small official matrix. Label remaining integrations experimental, community-maintained or host-provided. No one customer determines the list.

Official support requires conformance fixtures and real-service verification for the claimed version and mode. Include expiration, error mapping, filter parity, batch boundaries, version compatibility, partial failures and owned versus borrowed clients. Record unavailable tests separately. Do not equate missing credentials or a skipped dependency with passing.

## CLI and tooling

Use the public SDK for `init`, `validate`, `doctor`, ingestion, retrieval, queries and evaluation. Expose machine-readable results, explicit destructive targets, stable error categories and clear exit codes. Keep static validation offline. Connection checks and paid model probes require explicit selection. CLI invocations sharing documents across runs need an explicit persistent profile. Show where state is stored.

## Public website and Studio

| Surface | Scope and boundary |
|---|---|
| Public site and documentation | Static or pre-rendered pages with accessible navigation, version switcher, search, tutorials, technical reference and a configuration builder generated from the versioned schema. Export runnable examples and validate them with the matching SDK. |
| Public playground | Fixed, redistributable sample corpus. Show query, matched passages, ranks and configuration effects. Publish a reproducible fixture or run a bounded local demo. Mark recorded and simulated outputs. Never accept private provider credentials or run arbitrary user extensions. |
| Studio | Optional local application backed by a private SDK session. Select a configured project, inspect ingestion, search with citations, compare configurations and inspect permitted trace and cost details. Reuse the same policies and limits. |
| Future server | A separate transport over authorized SDK operations. A remotely exposed administration console or general query service requires a separate deployment and identity review. |

For Studio, bind to loopback by default, authenticate the local browser session, validate origin and request intent for mutations, and scope projects and filesystem access. Never send provider secrets to browser storage. Escape document content and disable active content. Use read-only views by default and require confirmation for deletion. Display redacted diagnostics and make retention and export explicit.

Keep the existing site live while building its replacement. Preserve public routes and deep links, test 390 px and desktop navigation, keyboard access, overflow and search, then change deployment configuration in a reviewed cutover with rollback. Select the web framework against accessibility, schema integration, build complexity and maintenance. The design does not depend on a specific UI framework.

## Delivery checks

- Build the SDK, docs and Studio independently. Exercise the shared example corpus and schema compatibility whenever contracts change. Record the supported SDK version in each release.
- Verify the committed lock independently from dependency upgrade jobs. Install a clean wheel, build from the sdist and run minimal and expanded suites. Inspect both archives for license and type metadata. Require explicit review of unexpected skips.
- Track core statement and branch coverage and the agreed 90% core statement target. Gate on behavior independently. Keep versioned workload reports and migration notes. Scan release dependencies, verify artifacts and rehearse recovery.
- Keep paper design, measured capability and released support distinct throughout alpha, beta and release candidate testing. Stable release and any publish action remain subject to maintainer authorization.
