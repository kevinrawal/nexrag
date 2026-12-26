# Sharing a public PostgreSQL collection

The optional `PostgresCatalog` adapter supports public lexical search across application workers on a single writable PostgreSQL primary. The host provides an idle synchronous psycopg connection with the default tuple row factory. Each process opens its own connection. Install the `postgres` extra.

## Try two workers

Use a dedicated, empty test database. Set `NEXRAG_TEST_DSN` in the host environment. Run the following once to create the `nexrag_catalog` schema. All later connections omit `create=True`. Creation intentionally fails if that schema already exists.

```python
import os
import psycopg
from nexrag.v1.postgres import PostgresCatalog

dsn = os.environ["NEXRAG_TEST_DSN"]
with psycopg.connect(dsn) as writer_db, psycopg.connect(dsn) as reader_db:
    writer = PostgresCatalog(writer_db, create=True)
    reader = PostgresCatalog(reader_db)
    old = writer.ingest("Paris", source="guide", operation_key="guide-create")
    assert old.active_revision
    assert reader.retrieve("Paris").evidence[0].revision == old.active_revision
    new = writer.update(
        old.document_id,
        "Berlin",
        expected_revision=old.active_revision,
        operation_key="guide-edit",
    )
    assert reader.receipt("guide-edit") == new
    assert reader.retrieve("Paris").status == "insufficient_evidence"
    assert reader.retrieve("Berlin").evidence[0].revision == new.active_revision
```

Use a fresh opaque key for each intended mutation. A retry with identical inputs returns the original receipt, even after subsequent updates or deletion. After a connection loss or cancellation, check the key on a healthy worker before resubmitting. The host must retain keys long enough to cover the retry window.

For an asynchronous host, acquire the synchronous connection off the event loop. Use `worker = await PostgresCatalog.run_async(PostgresCatalog, connection)` and `result = await worker.run_async(worker.retrieve, "Berlin")`. Cancellation waits for admitted blocking work to finish. Configure finite connection, statement and lock timeouts at the host. Bound concurrent submissions. Return the connection to its pool only after the call drains. NexRAG leaves borrowed connections open and refuses to join an existing transaction.

## Operational limits

- One public collection per database, one schema owner and no untrusted SQL writers. The host manages database authentication, least-privilege roles, TLS, retention and backups. This profile provides no tenant controls, dense embeddings, replication freshness guarantees or distributed transactions.
- A metadata row serializes publication. Readers take shared locks on that row. A single transaction verifies passage positions, content and lexical postings before publishing the head and receipt. An acknowledged commit is searchable by subsequent calls to the same primary. Long-running searches or maintenance can delay writers.
- The default encoder case-folds Unicode words. The GIN index stores deterministic word hashes to keep keys bounded. Plaintext passages remain in PostgreSQL. Ranking uses the fraction of distinct query words present, then document ID and position. Limits are 65,536 code points, 1,024 passages per document and 100 results. For structured inputs, pass the exact parser chunks and a stable digest of the original bytes to `ingest_chunks`.
- Superseded chunks and postings are deleted transactionally. Receipts and tombstones persist. Database pages, write-ahead logs and backups can retain deleted bytes. Plan storage and retention accordingly.

## Migration and recovery

Run `worker.migrate("accentfold-v1")` to build a second lexical generation that ignores combining accents. Concurrent changes invalidate the observed publication epoch and abort the migration. Retry on a quiet collection. A successful cutover retires the previous postings in that transaction and fences all existing handles. Reopen the workers. To return to the original behavior, rebuild with `"casefold-v1"`. Cutover verifies the entire collection while holding the writer lock, so budget a maintenance window. This tests lexical encoder replacement only.

Restore the complete schema to a **separate offline database**. Reconcile all edits and deletions since the backup using authoritative host records. Run `PostgresCatalog(connection).adopt_restored()` before switching traffic. It checks canonical membership, the active lexical index and current head receipts, then rotates the catalog identity. Discard all existing handles and reopen the workers. If verification fails, keep the database offline. This check cannot establish whether a backup is current or recover changes missing from it.

## Reproduce qualification

From the repository root on Linux x86-64 with Python 3.12, run the suite in a disposable environment. The fixture starts PostgreSQL 16.2 on a private Unix socket, disables TCP and creates isolated temporary databases. Its bundled server is for local tests only. Use a currently patched server for a deployment and rerun the checks against each target version before advertising support.

```sh
uv run --no-project --with . --with pytest --with pgserver==0.1.4 --with 'psycopg[binary]==3.3.11' python -m pytest -q tests/integration/test_v1_postgres.py
```

The suite exercises two processes, competing writers, exact replay, failed index verification, stale schema and generation fences, cancellation, and a real `pg_dump` and `psql` restore. An optional-dependency skip leaves that environment unqualified.
