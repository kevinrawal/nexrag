# Public SQLite dense generation evidence (#136)

Run from the checkout on Python 3.12 with FTS5. All data is local and temporary.

```sh
uv run --extra dev pytest tests/unit/test_v1_indexed_storage.py
uv run --extra indexed python -m engineering.qualification.indexed_storage_demo
uv run --extra indexed --with psutil python -m engineering.qualification.indexed_storage 10000
uv run --extra indexed --with psutil python -m engineering.qualification.indexed_storage 100000
```

The [demo](indexed_storage_demo.py) pins the parent reader after ranking.
A child replaces or deletes the document and publishes. Its cleanup must defer,
the parent must reject the stale selection and the next read must reflect the
change. A process exit during a same-epoch republish preserves the old valid
generation. After a mutation, exits during staging and before manifest commit
both leave dense reads unavailable until another process rebuilds.

## Contract and differences from [#132](publication.md)

* The private SQLiteIndex operates on an existing public Catalog. The optional
  region is a nonnegative SQLite integer keyed by document ID. Omitted regions
  on ingest are unassigned, and edits retain existing regions by default.
  Region-only edits advance the revision and epoch. All rows or a single
  Region equality are supported. FTS5 and the bounded exact path keep their
  existing semantics. Protected catalogs are rejected.
* One manifest slot per catalog serves one profile at a time. The additive
  tables leave the catalog version unchanged. Every managed write, including
  an older client's write, advances the authoritative epoch. Readers require
  a matching epoch even when a previous manifest pointer remains in SQLite.
* A builder claims a fresh fence under BEGIN IMMEDIATE. It reads a consistent
  snapshot, releases the transaction, encodes and syncs a unique file under
  `<catalog>.nexrag-index/`, then verifies the bytes and independently scans
  SQL membership again. The ordered digest covers incarnation, epoch, format,
  encoder ID, revision, dimensions, generation and each complete occurrence
  including region, label, text and offsets. The short publication transaction
  checks epoch, fence and file identity before swapping the pointer. A failed
  builder leaves an unreferenced file. Keep the catalog and its private
  directory on one trusted local filesystem with SQLite locks.
* The first read recomputes membership and checks file length and SHA-256.
  Warm reads reuse verified immutable bytes in memory and compare the SQL
  manifest plus file identity, size and modification time. Only managed
  mutations are supported. This assumes no external rewrite preserving file
  metadata and no direct SQL changes bypassing the epoch. Checksums detect
  accidental damage, without authenticating hostile storage.
* The scan uses normalized little-endian float32 vectors, exact exhaustive
  scores within the selection and a stable cutoff ordered by document,
  revision and position. Float32 rounding can differ from the bounded Python
  ranker. Empty selections skip encoding. At handoff BEGIN IMMEDIATE checks
  the manifest and file again and verifies selected SQL rows against their
  occurrence digests. The result reflects that transaction. No callback or
  encoder runs under the writer lock. Other processes can write after commit.
* Missing, stale, damaged or busy storage raises IndexUnavailable. Rebuild
  from SQLite and call cleanup to collect unreferenced files. Shared pins on
  a rollback-journal database protect readers and builders. Cleanup returns
  false on contention and can be retried. Stop all workers for restore, restore
  a consistent SQLite backup, reopen, call reset_after_restore to clear the
  pointer and fence, build and clean up before restarting. A rollback cannot
  be detected automatically. These tests cover process exit, not power loss.

## Measurements

One Windows run per size, CPython 3.12.1, SQLite 3.43.1 and NumPy 2.4.6.
The [driver](indexed_storage.py) bulk-loads the [#133 fixture](representative.md)
with padded document IDs and its 384-dimensional CRC32 encoder. It warms one
generation, rebuilds the same workload and opens a second reader while the
original remains resident. Times are milliseconds.

| Passages | Stage including encoding | Readback and membership | Publish | Writer lock estimate | First verified query |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 2896.8 | 139.0 | 8.16 | 5.12 | 173.2 |
| 100,000 | 23371.8 | 1327.7 | 8.49 | 6.24 | 1344.7 |

Publication includes connection setup and commit. Lock time runs from inside
the acquired transaction through connection close, excluding acquisition and
the separate initial fence reservation. First read excludes catalog open and
may benefit from OS file cache. Warm p95 uses the 48 ordinary queries per
slice, top ten, including query encoding, SQLite checks and evidence fetch.

| Passages | All | Region 0 | Region 3 | Region 7 | Absent 8 | Peak process RSS bytes | Two files plus catalog bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 16.83 | 13.63 | 13.70 | 13.74 | 12.73 | 92,082,176 | 37,490,688 |
| 100,000 | 26.86 | 20.92 | 15.98 | 15.46 | 13.24 | 431,669,248 | 376,172,544 |

Each generation takes 1,536 bytes per passage. Disk figures sum regular
files after publication, excluding transient WAL peaks. RSS includes setup,
both verified readers and staging. Interleaved regions can require extra
gather memory. The #133 backend-only scan excluded these storage checks.
These sizes are test workloads. They establish no capacity or latency promise.
