# ADR 02 · Document revisions and index ownership

**Accepted design** · [Architecture](README.md) · [Ingestion audit](../audits/0.5.0/ingestion.md) · [Demonstration](verification.md#sqlite-experiment)

## Two contracts for integration

| Contract | Source of truth | What NexRAG can promise |
|---|---|---|
| Managed documents | A transactional catalog holds the active revision, permissions, index generations and recovery records. | Publication, deletion, revision checks and cleanup for supported stores. |
| Existing search service | The customer's service owns writes, current versions and source permissions. | Read-only retrieval under the declared contract. Enforce SDK policy at its own boundaries. Reject managed mutations. |

Start with managed local storage. Use an isolated SQLite database per in-memory engine, with a small bounded lexical implementation when FTS5 is absent. Advertise the selected strategy. Explicit persistent FTS5 profiles require FTS5. A file-backed database suits one host with serialized short writes. Disable cross-host use of the SQLite profile. Multi-worker service deployments need a transactional shared catalog. PostgreSQL is the first candidate. An existing database can host the catalog if it meets the same contracts. Redis and external search indexes are optional.

An external adapter returns stable evidence IDs, provenance, current authorization and revision information, plus a freshness capability. Without a trustworthy revision signal disable evidence and answer reuse between requests. Without provable access scope reject protected operation. A host can still use the adapter for explicitly public data. Never imply synchronization, deletion or recovery guarantees for customer-managed data.

## Identities and state

| Entity | Identity and purpose |
|---|---|
| Collection | Store incarnation, host-bound tenant and collection ID. Maintain a monotonic publication epoch and selected index generation. |
| Document | Collection plus opaque ID. Map a connector's stable external ID within its source namespace. Filenames and titles are metadata. Keep the head generation even after deletion. |
| Revision | Unique write ID, expected head generation, content and metadata versions, policy references, parser and splitter versions and exact membership list. |
| Chunk | Immutable revision plus ordinal and original source location. Preserve repeated passages, page or section bounds and any derivation from original blocks. |
| Embedding value | Reuse only for identical effective input, preprocessing, encoder revision, shape and permitted sharing scope. Keep this identity separate from chunk membership. |
| Write operation | Scoped idempotency key, input fingerprint, expected revision, owner, fencing token, state, checkpoint and receipt. The same key with a different request is a conflict. |

Require caller-supplied keys for replayable durable writes, including creates. Retain deduplication records for a declared retry horizon and exclude expired operations from automatic replay.

A write progresses through **staging → verified → published → retired → reclaimed**. Failed and superseded stages enter cleanup. A deletion publishes a tombstone. An acknowledgement from one index is an intermediate event. Only the catalog commit changes the active revision.

## Write protocol

1. Authorize the operation on the target. Reserve a unique write ID and durable idempotency record where persistence is enabled. Record the expected generation and lease. Replays return the durable receipt or resume the same work. Deny ambiguous writes when state is unavailable.
2. Normalize incoming text or parser blocks. Preserve source, provenance, structure and access metadata. Enforce byte, page, expansion and chunk limits. Authorize any remote parser before sending content. Validate coverage and record intentionally omitted content. Skip unchanged work where all relevant settings match.
3. Stage immutable chunks, lexical entries and optional vectors under **unique revision-scoped row IDs**. Record exact membership before side effects. Reuse permitted embedding values. Validate counts, dimensions and finite values. A metadata-only change can reuse all unchanged vectors while issuing new revision-specific memberships.
4. Verify durable writes and the backend's documented search-readiness barrier. A successful write response alone is insufficient on eventually consistent stores. If visibility cannot be established, leave the prior revision live, return a pending or failed receipt and reconcile later. Only certify a strict read-after-publish profile with a tested barrier.
5. Recheck write authorization. In one short catalog transaction check the current head, lease, fencing token, authorization epoch and index generation, publish the verified pointer, advance the collection epoch and persist the receipt, retirement record and invalidation event. A concurrent loser receives a conflict. No remote call occurs inside this transaction. A local store can commit index and pointer changes together.
6. Deliver invalidations from the durable event log. Readers check authoritative versions even if event delivery stalls. Confirm outcomes for each source of a batch. Resume only uncommitted sources. The batch has no implied all-or-nothing guarantee.

**Why unique writes matter.** Two workers can both read generation 7. If they write the same IDs for generation 8, the losing writer could overwrite or reclaim the winner's vectors. Give each attempt a unique namespace and publish one winner with a conditional update. Cleanup requires matching ownership, expiry and a fresh reference check.

## Lifecycle exceptions

- **Revocation.** Apply an authoritative deny or access-epoch change immediately, independently of reindexing. A combined restrictive edit and failed content update must leave the old document restricted. Remote policy changes require server participation for atomic revocation. Check current policy and a catalog-side authorization epoch. Require coordinated fencing for strict write revocation. Delay grants until all required data is ready. Readers check current policy at each disclosure boundary.
- **Delete.** Authorize and conditionally publish a tombstone. Advance the epoch immediately. Retire cached evidence, derived answers, session references and pending evaluations. Purge physical copies under a documented retention policy. Track outstanding deletions separately from logical invisibility. Reject late writes against earlier generations.
- **Recovery.** On restart reconcile staged and committed operations using the manifest and receipt. Recheck external rows by exact IDs. Bound cleanup retries and surface unpurged stages. A timeout after commit requires receipt lookup before retry. Protect active readers with bounded leases or immutable retained versions. A reader with an expired lease must restart or stop.
- **Model migration.** Build a side-by-side index generation. Replay intervening changes to a known watermark, verify coverage, then switch the encoder and index pointer together only if the collection watermark still matches. Catch up and retry on conflict. Reject or rebuild stages against an older generation. Keep the old generation until rollback retention and readers expire. Reconcile changes before any rollback.
- **Restore.** Restore canonical content, manifests, access records and index definitions into a fresh incarnation. Reapply current revocations and deletion records before serving. Rebuild derived indexes or verify saved vectors, and discard obsolete caches. If the host cannot reconcile policy, keep protected reads unavailable.
- **Connectors.** A sync job only advances its cursor after durable outcomes. Treat rename as a metadata update when the external ID is stable. Require a complete listing or explicit deletion event before inferring removal. A partial listing must never trigger mass deletion.

## Cost and limitations

For SQLite FTS5 keep staged content outside the live full-text table. Update live rows in the same transaction as the head. A join can hide unpublished rows while their statistics still affect ordering. For strict rank isolation, use a physically scoped index or rescore the complete eligible set with scoped statistics before limiting. Reject that profile if neither is available.

Persisting canonical evidence, revision manifests and deferred cleanup consumes additional storage. A collection-wide epoch deliberately favors correctness over fine-grained cache reuse. Measure contention, invalidation rates, storage amplification, recovery time and indexing lag. A search backend with no conditional publishing or readiness guarantee needs a qualified catalog integration or a narrower feature set. A distributed transaction spanning unrelated vendor services is outside the contract.
