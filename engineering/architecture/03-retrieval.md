# ADR 03 · Retrieval and disclosure policy

**Accepted design** · [Architecture](README.md) · [Retrieval audit](../audits/0.5.0/retrieval.md) · [SDK state audit](../audits/0.5.0/sdk.md)

The host authenticates users and owns grants. NexRAG decides whether an operation may proceed using trusted host context and configured policies. Local public mode has no tenant guarantees. A protected profile requires a policy provider and an approved storage binding. Missing identity, an indeterminate policy result or an unsupported mandatory constraint stops the operation. A model, user prompt or search option cannot establish identity.

## From question to evidence

1. **Admit.** Start a trace and total deadline. Validate size and limits, bind a trusted target, check admission and authorize the requested action. Resolve current catalog, store incarnation, index generation and policy versions. Never create a collection on read.
2. **Constrain.** Intersect mandatory scope, configured predicates, policy constraints and user filters. Use a typed expression tree with equality, membership, ranges and Boolean composition. Define missing fields, nulls and types in one contract. Unknown operators fail validation. An empty allowed set produces no evidence. Backend-specific JSON belongs in adapters.
3. **Reuse cautiously.** Look up only after resolving scope and policy. On every hit revalidate the referenced documents, versions and permissions against current authority. Reject stale and unprovable entries. Generate a new request ID and timing record.
4. **Retrieve.** Lexical search can execute alone. Dense search checks query encoder compatibility with the published generation. For hybrid search execute qualified branches with the same constraints under one request budget. Enforce approved storage boundaries before ranking. A remote embedder must be permitted to process the query.
5. **Validate candidates.** Resolve candidate IDs and revision membership against the catalog. Discard staged, retired, wrong-scope or disallowed records. Preserve stable identity during sanitization. Duplicate text at two positions is two pieces of evidence. Collapse the same occurrence found by multiple branches.
6. **Fuse and rank.** Use configurable reciprocal rank fusion as the initial cross-provider default. Sum `weight / (k + rank)` for matching branches using positive `k`, one-based ranks and deterministic ID tie breaks. Preserve per-branch scores and ranks separately from fused and reranker scores. Apply content rules before invoking any reranker. Expose score provenance and avoid treating scores as probabilities.
7. **Assemble or return.** Recheck authority before returning evidence. For context, reserve system, history, question and generation tokens first, then pack the highest-value eligible passages. Preserve source references and disclose truncation. Use a matching tokenizer or a conservative bounded estimate. Reject unfit required inputs.
8. **Generate when requested.** Treat document text as untrusted evidence. Keep instructions, tools and content structurally separate. Require approved destinations and output checks. Link citations to delivered evidence IDs. Mark unverified claims explicitly. A citation link alone cannot prove factual support.

## Backend capability rules

| Concern | Required behavior |
|---|---|
| Tenant and mandatory document restrictions | Enforce before ranking via supported native predicates, a physically isolated target or an authorized candidate set. Reject an incompatible protected path. Never retrieve globally and use a final top-k filter as the sole policy. |
| Current revision | Prefer a pre-ranking join to active membership. A derived index may return stale opaque candidates inside a trusted scope. Check membership before fetching or using payloads. Refill within page, time and cost limits. Strict completeness requires a backend that can actually deliver it. |
| Approximate search | Even compliant ANN search may miss relevant records. Report incomplete scans or saturated candidate budgets explicitly. Refill cannot prove recall. Measure recall on a labeled corpus. |
| External read-only search | Require attestable scope and policy enforcement at the provider boundary. If it cannot supply a valid snapshot or recheck a returned reference, restrict reuse and reject operations needing those guarantees. |
| Unavailable branch | Fail by default. An explicitly approved fallback must preserve mandatory policy, report omitted branches and remain within budget. No model-only fallback for a failed retrieval. |

For a remote index with lagging permissions, deny access at the current authority first. A stale index must not broaden the authorized candidate set. Wait for an updated security filter, use an authoritative allowlist or reject the protected path. Classification of a trusted internal store is explicit. Redacting after an external processor saw the original text cannot restore confidentiality.

## Freshness and disclosure

Capture a read generation for each request. A coherent snapshot protects consistency during search. **A new check against current authority** protects disclosure. Use the collection epoch for search and cache reuse. At each outbound call and before delivery, confirm the current policy, store incarnation and every contributing document head, including evidence behind generated text. An unrelated publication can invalidate the cache without cancelling a stream. Read-only integrations must provide equivalent fresh checks for protected operations. Avoid long transactions across remote calls. On a mismatch, discard staged output, reauthorize and restart at most once within the remaining budget before the first evidence or text event. Never restart after that event. If still inconsistent, return a typed failure. A denied principal stops immediately.

The policy decision is valid at the last successful check. Already delivered bytes cannot be recalled. Recheck at consumer handoff, including previously queued events. Discard pending payloads on a failed check. On revocation stop future emissions and mark a partial stream terminated. Profiles requiring whole-answer checks buffer to a bounded limit before releasing anything. Strict real-time revocation across a remote service requires provider cooperation. Exclude unsupported guarantees from the advertised profile.

- **Cache.** Key by store incarnation, scoped collection, principal or proven equivalent permission set, policy version, catalog epoch, index and plan fingerprint, exact query bytes and effective options. Include the scoped conversation ID and history version for any conversational reuse, disabled by default. Retain immutable evidence references and permitted payloads only. Store conditionally against the original versions. A late writer can never insert into the new generation. Honor deletion, retention, TTL and memory budgets separately.
- **Sessions.** Namespace by tenant, principal and conversation. Bind sources to turns and revalidate before reuse. Discard affected derived history after revocation. Append exchanges atomically at a checked history version and reject conflicting writes. Require bounded storage, expiry and explicit authorized clearing. Disable protected sessions for unsupported backends.
- **Pipeline extensions.** External parsers, embedding providers, rerankers, generators, judges and exporters are separate disclosure destinations. Restrict data classes per destination. Apply required checks before transmission. Fail closed if a mandatory check fails. Evaluation queues hold scoped references and reauthorize when work starts.
- **Diagnostics.** Avoid leaking hidden record counts, raw inputs or internal access details through customer-facing errors, traces or explanations. Keep detailed denial diagnostics in authorized operational channels.

## Observable outcomes

A complete search may return `ok` or `insufficient_evidence`. A limited search returns `partial` with the relevant permitted evidence and reason. The default generation contract abstains for partial or insufficient evidence. Dependency outages, denied actions and budget exhaustion produce separate typed failures. Telemetry records the outcome even when the response contains no passages. Do not put restricted content in the terminal record.
