# Recover an interrupted local write

From the repository root, run the [demo](durable_retrieval.py) with Python 3.12 and SQLite FTS5.

```sh
uv run --no-project --with . python examples/durable_retrieval.py
```

The demo uses a temporary directory and terminates a child process at two controlled checkpoints. Only the demo uses the internal test hook. The application API is identical on AsyncNexRAG with async context management and awaited methods.

```python
from nexrag.v1 import NexRAG

with NexRAG(database="guide.sqlite") as engine:
    created = engine.ingest("Paris", source="guide", operation_key="guide-create-1")
    assert created.active_revision
    edited = engine.update(
        created.document_id, "Berlin", expected_revision=created.active_revision,
        operation_key="guide-edit-1",
    )
    assert engine.receipt("guide-edit-1") == edited
```

Choose a unique, non-secret key of 1–128 nonblank characters per intended change and keep it with the request. After an interruption, look up the key against the same file. A missing receipt means no committed result was visible at lookup. A concurrent write may still finish. Repeat the exact operation with the same key. Reuse with a different payload raises OperationConflictError. A replay returns the historical receipt even after deletion. Search for current evidence. Preserve the catalog and backups across restarts. Losing the file loses the deduplication history.

## What the demo establishes

| Interruption | Two existing readers | Reopened client |
|---|---|---|
| Before commit | Both see Paris | Retry can publish Berlin |
| After commit, before response | Both see Berlin | Retry returns the original receipt |
| Delete, then replay original create | No resurrection | No evidence |

One SQLite transaction serializes revision checks, passage changes, live FTS5 membership, head, publication epoch and receipt. Readers take a fresh snapshot per call. Blank lines separate passages. Positions start at zero and repeat text is retained at each position. A source-only update reuses the passage set. Search uses OR across literal terms with negated BM25 scores. File-backed scores are specific to that corpus. The ephemeral preview has different ranking and treats the entire text as one passage.

## Operating limits

- Use one trusted local file per public collection on a single host with WAL support. Only ingest initializes a missing catalog. File access needs write permission. The SDK checks schema version and store identity on each transaction. It rejects incompatible versions. There is no live encoder migration in this lexical profile.
- Writes serialize. SQLite may time out under contention. An admitted operation drains on async cancellation and can commit. Check the receipt. Never replace, move or copy an active file outside SQLite's backup protocol.
- Input bounds are 65,536 characters per document, 1,024 per source, 4,096 per query and 1–100 hits. No aggregate disk quota. Receipts and tombstones last for the lifetime of the file. Deletion removes live passage and search rows transactionally. SQLite pages, WAL and backups can retain bytes. This provides logical deletion only.
- No encryption, authorization, shared-service guarantees, cross-host locks or vector indexing. For [#48](https://github.com/kevinrawal/nexrag/issues/48), preserve distinct identities even with identical labels or bodies. Reuse unchanged content within a revision chain. Partial chunk diffing, embedding reuse and remote batch lookup remain separate work.

## Resource observation

Run `uv run --no-project --with . python examples/catalog_footprint.py` to repeat this [measurement](catalog_footprint.py). In one Python 3.12 run with SQLite 3.53.1, 100 replacements of a 49,152-character document peaked at 719,798 traced Python bytes after warmup. Files grew from 225,280 to 372,736 bytes and stayed that size after deletion and close. The test checks the deleted terms disappear. Tracemalloc excludes native SQLite allocations. This sample establishes neither a memory ceiling nor a latency target.
