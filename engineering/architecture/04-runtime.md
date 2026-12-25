# ADR 04 · Execution, failure handling and measurement

**Accepted design** · [Architecture](README.md) · [Operational evidence](../audits/0.5.0/operations.md)

## One implementation, two client lifetimes

Use one asynchronous execution path for each operation. Sync and async callers should observe the same decisions, sources, failures and trace structure. The audit showed divergent streaming behavior and lost evaluation work when a short-lived loop exited.

| Client | Runtime | Constraints |
|---|---|---|
| `AsyncNexRAG` | Bind at open or first use to the host's running event loop. | Never stop the host loop. Reject use on another loop. Borrow only compatible clients. |
| `NexRAG` | Lazily start one long-lived loop on a dedicated thread per open engine. Submit calls thread-safely. | Reject calls inside a running loop and reentrant calls from the engine thread with guidance to use the async API. Reuse the engine across calls. |

Construct async resources on their owning loop. For the sync client accept a factory for resources that must be created there. Handle thread-affine blocking clients, including SQLite connections, with an owner thread or a qualified pool. Never pass a connection to an arbitrary worker. Propagate tracing context and explicit trusted request scope across boundaries. Recreate engines after a process fork. Serialize first open against close. Detect reentry from engine-owned callbacks on worker threads to prevent pool deadlocks.

A background thread costs memory and requires explicit cleanup. A per-call loop loses queued work. Two independent sets of pipeline logic double the policy paths. Measure cold start, warmed overhead, shutdown and idle memory before stabilizing either facade.

## Lifecycle and limits

- **Open.** Validate immutable options, build the dependency graph for selected operations, register ownership, then initialize lazily where compatible. On partial failure unwind owned resources in reverse order.
- **Admit.** Reserve bounded capacity before cross-thread submission. Reject excessive work before creating tasks or entering an unbounded executor queue. Set a total monotonic deadline and reserve budgets for tokens, bytes, estimated cost and attempts. Apply principal and shared quotas. Separate interactive work from ingestion and evaluation. A batch size bounds payload, a concurrency limit bounds active requests, and queue capacity bounds pending work.
- **Execute.** Offload blocking model checks, sync storage and parsing through bounded capacity. CPU-heavy work may require isolated workers. Keep a permit for a cancelled blocking call until the actual work stops. Limit provider concurrency across branches, calls and batches. Shared limits across processes require an external coordinator.
- **Close.** Reject admissions, signal active streams, drain tracked work up to the shutdown deadline, cancel remaining tasks and report unfinished jobs. Keep resources in use by residual blocking work alive until it ends. Treat an expired close deadline as incomplete shutdown. Close owned resources once in reverse dependency order and stop only the owned loop. Closing again is safe. Context managers are the preferred API.

## Retry ownership and recovery

Use one owner per operation. Prefer engine-managed retries with provider retries disabled. If a borrowed client has its own opaque retry policy, disable outer retries and report that strict attempt counts are unavailable. Reject a profile requiring a guarantee the provider cannot enforce.

| Condition | Default outcome |
|---|---|
| Transient read, throttling or service error | Respect retry-after, jittered backoff, total attempt ceiling and remaining time. Charge every attempt. |
| Ambiguous mutation | Resolve the operation receipt before deciding to retry. No blind replay. |
| Invalid input, policy failure, incompatible dimensions | Stop immediately with safe diagnostics. |
| Repeated dependency failure | A circuit breaker can isolate the failing target. Probe recovery with limited concurrency. Never cross a data boundary as a side effect. |
| Cache or optional telemetry unavailable | Continue without the optional feature and count the failure. A required audit sink follows its explicit fail-closed contract. |
| Model fallback | Allow only named, approved profiles with equivalent policy and adequate budgets. A different embedding space requires a compatible index generation. |

## Streaming contract

One producer task owns the provider stream. Consumers use a bounded channel with a separate completion signal. Backpressure stops producer reads. Breaking out of iteration requires explicit close or leaving the stream context. Closing wakes a producer blocked on a full queue and a consumer blocked on an empty queue.

Expose start, evidence where permitted, text deltas and one terminal outcome with available usage, partial status and trace ID. Check policy at consumer handoff. Discard queued payloads on revocation. Once any evidence or text has been emitted, prohibit restart, replay and provider failover. Record exactly one terminal outcome for success, failure, policy block or cancellation even if a disconnected consumer cannot receive it. Return errors with partial metadata directly to the caller. Do not require another iteration after an exception to discover the outcome.

## Observability and evaluation

Join the application's trace when supplied. Create a request span before admission, child spans per attempt and one final outcome. Avoid registering global exporters in library code. Emit structured events with bounded cardinality and redaction before dispatch. Separate billed usage from estimates and mark missing values unknown. Keep raw content collection off by default. Observer failures must be visible through a separate bounded health signal.

Evaluation jobs have independent capacity, timeouts, sampling and cost limits. Validate the judge response against a strict typed schema. Distinguish a measured zero from malformed output, unavailable service, abstention and inapplicable samples. Retain valid sample counts and error rates beside every aggregate. No quality gate may pass without sufficient valid data.

Offline comparisons pin a dataset version, split, plan fingerprint, index and model revisions, seed where supported and evaluation method. Compare retrieval recall, claim support, citations, tail latency and cost on the same inputs. Report variability and limitations for nondeterministic providers. Presets are versioned and inspectable. Later optimization may recommend a new plan only after evaluation under the same resource and policy bounds. Production changes require explicit adoption.
