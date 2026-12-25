# Architecture verification

**Design evidence** · [Architecture](README.md) · [Audit reference](../audits/0.5.0/README.md)

## Production acceptance matrix

The rows below specify future SDK tests. Passing the SQL experiments below does not satisfy any release gate. Use deterministic fake providers in the common suite and repeat applicable cases against each real provider before granting support.

| Audit finding | Scenario | Pass condition |
|---|---|---|
| ING-01 · lost revision | Interrupt replacement before verification, before commit and after commit before acknowledgement. Restart and retry with the same key. | The last complete revision survives. Receipt lookup resolves uncertain outcomes. A replay creates no additional publication. |
| ING-02 · identity and metadata | Store two identical passages and two documents with the same label. Change permissions alone, then reorder passages. | Positions and IDs remain attributable. Permission changes take effect without re-embedding unchanged inputs. |
| Q1 · stale hybrid evidence | Warm dense, sparse, hybrid, session and answer caches in two workers. Replace Paris with Berlin without changing row count. Delay invalidation and finish an old query late. | New requests see Berlin only for that document. Old writes cannot populate the new generation. A tombstone suppresses every derived result. |
| Q2 · inconsistent filters | Compare configured filters, trusted restrictions and caller predicates to an independent eligible-ID set on a small exact fixture. | All branches honor intersections before limiting. No results outside scope. Unsupported predicates fail before search. Measure approximate recall separately. |
| Q3 · outbound disclosure | Use a recording parser, embedder, reranker, generator, evaluator and exporter. Configure different permitted content per destination. | Every payload matches the relevant policy. A failure of a required check stops affected calls. Trace content stays redacted. |
| SDK-04 · scope and state | Give two readers access, warm histories and revoke one. Pause a stream before dequeue, change permissions and resume. | The revoked reader gets no new evidence, cached text or queued output. Its stream terminates once. The authorized reader retains access. Repeat for write and delete. |

## Additional qualification checks

- Race two writers from one generation. Reclaim the losing stage, then replay it after deletion. Confirm the winner survived cleanup and the document cannot be resurrected. Switch index generations during a write and verify stale encoder rows cannot publish.
- Pause a consumer with its event queue full. Close it, cancel the producer and check that tasks, permits and borrowed clients have the expected lifetime. Gate token two on receipt of token one. Confirm intentional full-output buffering and one terminal event. Test an unrelated edit during a stream.
- Replay the audit's 100 embedding batches and 50 blocked evaluations. Bound active and pending work, check heartbeat progress under blocking calls and reconcile terminal counts. Check actual transport attempt counts for zero retries, throttling and provider outage.
- Check two engines under a host-owned trace provider. Observe one parent per request, no global provider replacement, fresh cache-hit metadata and successful cleanup after partial startup. Reject malformed evaluation responses as invalid rather than assigning quality scores.
- Run the credential-free example from an installed wheel offline. Test the explicit FTS5 profile on builds with and without that extension. Verify injection, invalid settings, exported configurations, CLI persistence and browser workflows. Run both sync and async clients against the same behavioral fixtures.

## SQLite experiment

Executed with CPython 3.12.14 and SQLite 3.53.1 with FTS5 enabled. Run each block as a standalone Python script with assertions enabled. The first creates one temporary file, two writer connections and one long-lived reader. Writes are deliberately interleaved in a fixed order. This models visibility and conditional publication for a single document. It omits actual SDK policy, crashes, simultaneous threads and remote indexes.

**Observed.** Both repeated positions survived. Unpublished rows stayed out of the visible set. The first conditional update succeeded, the rival update failed, and an old read transaction still saw Paris after revocation. A fresh read denied the guest and returned Berlin to the editor. The stale writer could not reverse deletion. This is why the SDK must use a fresh authority check before disclosure.

```python
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as tmp:
    db = Path(tmp) / "demo.db"
    a, b, reader = [sqlite3.connect(db) for _ in range(3)]
    a.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE head(doc TEXT PRIMARY KEY, rev TEXT, generation INT);
        CREATE TABLE permit(actor TEXT PRIMARY KEY, allowed INT);
        CREATE VIRTUAL TABLE passage USING fts5(rev UNINDEXED, body);
        INSERT INTO head VALUES ('guide', 'r1', 1);
        INSERT INTO permit VALUES ('editor', 1), ('guest', 1);
        INSERT INTO passage VALUES ('r1','Paris'), ('r1','Paris');
    """)

    def search(conn, actor):
        return conn.execute("""
            SELECT p.body FROM passage AS p
            JOIN head AS h ON p.rev = h.rev
            JOIN permit AS u ON u.actor = ? AND u.allowed = 1
            WHERE passage MATCH 'Paris OR Berlin OR Oslo'
            ORDER BY rank, p.rowid
        """, (actor,)).fetchall()

    def publish(conn, base, revision):
        with conn:
            return conn.execute("""
                UPDATE head SET rev = ?, generation = generation + 1
                WHERE doc = 'guide' AND generation = ?
            """, (revision, base)).rowcount

    reader.execute("BEGIN")
    old = search(reader, "guest")
    assert old == [("Paris",), ("Paris",)]
    with a:
        a.execute("INSERT INTO passage VALUES ('r2a', 'Berlin')")
    with b:
        b.execute("INSERT INTO passage VALUES ('r2b', 'Oslo')")
    assert search(b, "editor") == old
    assert publish(a, 1, "r2a") == 1
    assert publish(b, 1, "r2b") == 0
    with a:
        a.execute("UPDATE permit SET allowed = 0 WHERE actor = 'guest'")
    assert search(reader, "guest") == old
    reader.commit()
    assert search(reader, "guest") == []
    assert search(reader, "editor") == [("Berlin",)]
    assert publish(a, 2, None) == 1
    assert publish(b, 2, "r2b") == 0
    assert search(reader, "editor") == []
    print("Staged rows hidden, competing writer rejected, old snapshot stale,")
    print("new read revoked, deleted document absent, stale writer rejected.")
    for conn in (a, b, reader):
        conn.close()
```

## Ranking experiment

FTS5 can compute ranking statistics over the entire virtual table even when the query returns only live rows. This deliberately stages rows in the wrong place to demonstrate the effect.

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE VIRTUAL TABLE docs USING fts5(rev UNINDEXED, body)")
db.executemany("INSERT INTO docs VALUES (?, ?)", [("live", "Paris"), ("live", "Berlin")])
query = """
    SELECT body FROM docs
    WHERE docs MATCH 'Paris OR Berlin' AND rev = 'live'
    ORDER BY rank, rowid
"""
print(db.execute(query).fetchall())
db.executemany("INSERT INTO docs VALUES (?, ?)", [("staged", "Paris")] * 4)
print(db.execute(query).fetchall())
db.close()
```

**Observed.** The order changed from Paris then Berlin to Berlin then Paris. The eligible rows were identical. The [revision design](02-revisions.md) keeps staged rows outside the active FTS table. A strict rank-isolation test must check ordering and scores after edits in another scope, in addition to membership. Repeat on every supported SQLite version. The fixture establishes a counterexample on this build, not a portable ranking expectation.
