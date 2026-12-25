# ADR 01 · One SDK with independent operations

**Accepted design** · [Architecture](README.md) · [Evidence from the current SDK](../audits/0.5.0/sdk.md)

The old factory requires a generation model even for indexing. A caller should be able to search locally, hand evidence to an agent, or ask for an answer using only the dependencies that operation requires.

## Public examples

These are design examples for v1. They are not runnable against 0.5.0.

### A first search

```python
from nexrag import NexRAG

with NexRAG() as rag:
    receipt = rag.ingest("Bicycles travel free on weekends.", source="rail-guide")
    result = rag.retrieve("bicycles")
    for hit in result.evidence:
        print(hit.text, hit.source, hit.revision)
```

The default is public, ephemeral, in memory and lexical. It opens no network connection, reads no implicit project files and downloads no models. The text argument is always content. A path or URL string never triggers an implicit fetch. A call to `query` without generation enabled raises a capability error before retrieval. Persistence and protected access are explicit choices. `source` is a display label. The returned document ID identifies the record for future writes.

### A host-owned tool

```python
from nexrag import AsyncNexRAG

async def serve(config, components, requests):
    async with AsyncNexRAG(config=config, components=components) as engine:
        async for request in requests:
            scoped = engine.for_context(request.trusted_context)
            result = await scoped.retrieve(request.question, top_k=5)
            await request.send(result)
```

The host supplies a validated retrieval-only profile and borrowed provider objects. It authenticates each request. `for_context` creates a short-lived view of the engine, with no client duplication or mutation of global state. The host exposes a wrapper accepting text and bounded options to an agent. The model cannot select the tenant, storage credentials, collection or policy. Only a principal already authorized for the operation can receive a result.

### A durable worker

```python
from nexrag import NexRAG

with NexRAG.from_config("indexer.yaml") as engine:
    write = engine.ingest(
        "Weekday fare applies.", source="rail-guide", idempotency_key="rail-create-1"
    ).require_committed()
    updated = engine.update(
        write.document_id,
        "Bicycles travel free on weekends.",
        expected_revision=write.active_revision,
        idempotency_key="rail-edit-2",
    ).require_committed()
    engine.delete(
        updated.document_id, expected_revision=updated.active_revision,
        idempotency_key="rail-delete-3",
    ).require_committed()
```

Proposed `indexer.yaml` for a single host with SQLite full-text search support, using non-sensitive public data.

```yaml
version: 1
access: public
capabilities: [ingest]
storage:
  provider: sqlite
  path: ./rail.db
indexes:
  lexical: sqlite_fts5
```

`ingest` as a capability includes authorized mutations. In protected mode each example mutation requires a scoped view. Use a new caller-generated key per intended mutation and reuse it across retries. On an unknown outcome, call `engine.receipt(idempotency_key)` under the original scope. The example uses fixed keys for one sequence. `require_committed()` returns the receipt on commit and raises a typed error otherwise. The worker needs no query model or generation credentials. A reader can open the same catalog with compatible index settings and a separate read-only configuration.

## Contracts

| Operation | Inputs and output | Required capability |
|---|---|---|
| `ingest`, `ingest_documents`, `ingest_batch` | Text, typed byte input or normalized documents. Return ID, attempted revision, active revision, outcome, acknowledged counts, commit state and trace ID per source. | Write access, parser when needed, selected index writers |
| `update`, `delete` | Stable scoped ID, expected revision and optional operation key. Permit metadata-only patches. Return a write receipt. | Write access and revision authority |
| `retrieve` | Query, optional typed narrowing filter and bounded limit. Return authorized evidence, status, diagnostics and trace ID. | Search capability. Only a dense branch requires a query encoder. |
| `context` | Query and token budget. Return the selected passages, rendered context, token accounting and citation map. | Retrieve plus context builder |
| `query`, `stream` | Query and bounded generation settings. Return an answer or typed outcome, sources, claim links when available and usage. | Context and approved generator |
| `validate`, `describe`, `health_check`, `explain` | Redacted capability plan, explicit provider health checks or an execution explanation | Validation and plan inspection are offline. Cost-bearing execution requires an explicit call. |
| `evaluate`, `compare` | Versioned dataset and candidate plans. Return independent measured quality, latency and cost with sample validity. | Selected evaluators and isolated test stores |

Each client exposes the same operation names. Async calls are awaited. Streams use a context-managed iterator or an async context-managed iterator, with explicit early close. Results use immutable nested values. A successful no-match, an incomplete search, a policy denial and a dependency failure are distinguishable. Typed failures carry a stable code, stage, retry guidance and trace ID. Exceptions presented to callers exclude original sensitive payloads.

## Configuration resolution

1. Start with versioned defaults for explicitly enabled operations. Apply the named preset and optional single parent, then the current file and explicit Python overrides. Resolve paths relative to their declaring file. Reject unknown versions, parent cycles, mixed roots and unrecognized keys. Validate before connecting.
2. Parse YAML safely before resolving typed environment or secret references. Resolve secret handles only where needed. Keep values out of `describe`, exported files, logs and exception messages. Report field path, location and remediation. Profiles never weaken policy.
3. Bind components by interface. An injected client for a declared provider is borrowed. A supplied component replacing an incompatible provider declaration is a configuration error. Record ownership, model revision, dimensions and capabilities. A live client cannot be serialized. Export a required binding name and validate it on reimport.
4. Compile only enabled operations and prerequisites. Reject impossible combinations such as protected hybrid retrieval with an unscoped sparse provider. Produce a redacted plan fingerprint. Per-call overrides are allowlisted and may only narrow policy, scope, costs and limits. Changes to immutable settings require a new plan.

Use a typed configuration schema shared by Python, YAML, CLI and the web builder. Generate JSON Schema for editors. Validate registered provider options with their own schemas. Use explicitly registered factories for trusted extensions. Do not load arbitrary classes from user-controlled content.

## Extension boundary

Expose typed protocols for sources, parsers, splitting, encoders, revision catalogs, indexes, search, reranking, policy, context, generation, evaluation, telemetry and state. A provider declares supported operations, limits, filter semantics, data destinations, consistency and close behavior. Back those declarations with contract tests. Hooks receive scoped values and limited stage capabilities. Arbitrary injected Python is trusted host code and runs in process. Direct component calls carry only the component's guarantees.

A generic user-programmable workflow language would multiply execution paths before the contracts stabilize. Use explicit operation plans, deterministic routing and replaceable strategies initially. Keep room for bounded multi-hop retrieval by passing an operation budget and provenance through each plan. General agent orchestration is outside the engine.
