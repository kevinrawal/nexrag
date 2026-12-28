# Operate public SQLite dense retrieval

This guide covers the public SQLite indexed profile on one trusted host. It
uses the catalog and its sibling `<catalog>.nexrag-index/` directory on the
same local filesystem, with SQLite locking available to every process. The
SQLite catalog backup is authoritative. An index directory may be copied for
reuse, or omitted and rebuilt after restore. Use NexRAG managed writes for all
catalog changes; direct SQL edits bypass the index epoch checks.

## Build, serve, and rebuild after edits

Configure one stable encoder identity, revision, and vector dimension in the
profile. Keep the same profile and compatible encoder on every writer and
reader. Ingest and edit through the normal client. Every committed managed
change makes the prior dense generation unavailable until a new build is
published. Lexical `strategy="lexical"` search remains available during that
interval.

```python
from nexrag import IndexUnavailable, NexRAG, SQLiteIndexProfile

profile = SQLiteIndexProfile("transit", "encoder-v1", dimensions=384)

with NexRAG(database="transit.sqlite", index_profile=profile) as client:
    snapshot = client.build_index(encoder)
    print(snapshot.generation, snapshot.count)
    try:
        hits = client.search_indexed("tram timetable", encoder=encoder)
    except IndexUnavailable:
        # Keep dense traffic unavailable while a current generation is absent.
        # A lexical search can be used independently if appropriate.
        snapshot = client.build_index(encoder)
        hits = client.search_indexed("tram timetable", encoder=encoder)
```

For a steady edit workload, schedule a rebuild after the write batch, then
verify a dense query before routing dense requests to that generation. A
successful build stages and validates a fresh immutable generation before a
short publication transaction swaps the pointer. A failed build can leave an
unreferenced sidecar; retry a build from the catalog and run
`cleanup_index()` after publication. Cleanup returns `False` if a concurrent
reader or builder holds a generation pin. Retry it after those operations
finish. Pins are held for an operation, not for the lifetime of an open client.

For the public API walkthrough, see the [indexed retrieval example](sqlite_indexed_retrieval.md).

## Restore procedure

On restore, stop all readers and writers first. Restore a consistent SQLite
backup. If reusing a copied index directory, restore it beside the catalog.
Then open one client with the intended profile and run
`reset_index_after_restore()`, `build_index(encoder)`, and `cleanup_index()`.
Verify a dense read before restarting the other clients. The rebuild makes the
restored catalog authoritative whether the sidecar was copied or recreated. A
rollback cannot be detected automatically.
The qualification exercises process exits during staging and publication;
they do not establish power-loss durability or hostile-storage protection.

## Reproduce the edit-visibility qualification

The driver uses the public representative fixture and an installed candidate
wheel. It creates an isolated temporary catalog, builds an initial generation,
applies five managed edits, confirms dense reads fail between edits and the
next verified read, then measures rebuild and cleanup. It also invokes cleanup
during the first verified read to check that the active operation pin defers
pruning. No external provider or paid service is used.

The first-edit-to-verified-read interval starts immediately before the first
edit and includes the first verified search. That search duration includes the
ranked-read cleanup probe.

From the repository root on Windows, build a candidate wheel and isolated
runtime, then run both sizes in fresh Python processes:

```powershell
uv build --force-pep517 --wheel --out-dir ..\nexrag-indexed-wheel
uv venv --python 3.12 ..\nexrag-indexed-wheel\runtime
uv pip install --python ..\nexrag-indexed-wheel\runtime\Scripts\python.exe `
  '..\nexrag-indexed-wheel\nexrag-1.1.0-py3-none-any.whl[indexed]' numpy==2.4.6 psutil==7.2.2
..\nexrag-indexed-wheel\runtime\Scripts\python.exe -I `
  engineering\qualification\indexed_operations.py 10000
..\nexrag-indexed-wheel\runtime\Scripts\python.exe -I `
  engineering\qualification\indexed_operations.py 100000
```

The isolated interpreter imports NexRAG from the installed wheel; the driver
adds only the checkout's qualification fixture modules after that import. The
wheel package path should point into the runtime's `site-packages` when
checking a run. Keep each run's JSON output with the host and wheel identity.

## One local run

Windows 11 build 26300, CPython 3.12.1, SQLite 3.43.1, NumPy 2.4.6,
psutil 7.2.2, AMD Ryzen 5 5500U. The workload has one passage per document and
384-dimensional fixture vectors. These are qualification observations from
one machine, not supported capacity limits or latency guarantees. The 100k
case is a stress workload; it does not establish 100k as a supported size.

| Passages | Five edits (ms each) | First edit start through fifth edit (ms) | First edit start through verified read (ms) | Rebuild (ms) | Stage (ms) | Encoder (ms, included in stage) | Readback and membership (ms) | Publish (ms) | First verified read, including pin probe (ms) | Warm p95 (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 40.49, 12.18, 14.35, 12.50, 12.56 | 138.08 | 2,434.51 | 2,150.56 | 2,022.18 | 587.42 | 119.00 | 7.41 | 144.88 | 18.64 |
| 100,000 stress | 25.41, 18.18, 13.51, 13.53, 34.04 | 156.19 | 21,873.92 | 20,416.87 | 19,298.90 | 5,596.22 | 1,096.55 | 7.47 | 1,299.36 | 28.80 |

Stage timing includes encoding and generation file creation/sync. Encoder time
is measured around fixture encoder calls and is a component of stage time.
Readback and membership, followed by publish, use the driver's internal
qualification checkpoints. The stage includes encoder calls and generation
file creation/sync. The unavailable interval through the fifth edit is separate
from the full interval through the first verified read, which additionally
includes rebuilding and the first search. The first verified dense read opens a fresh
generation in the SDK client and includes SDK search work; the OS cache may
already contain the index because the same process just built it. Warm p95 is
the nearest-rank 95th percentile of 48 fixture queries, including query
encoding and evidence validation.

| Passages | Start RSS (MB) | End RSS (MB) | Sampled peak RSS (MB) | Catalog + index before edits (MB) | Catalog + both generations before cleanup (MB) | Cleanup during read pin | Cleanup after read |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 10,000 | 55.2 | 67.5 | 114.3 | 22.1 | 37.5 | deferred | succeeded |
| 100,000 stress | 54.0 | 73.1 | 621.5 | 222.6 | 376.2 | deferred | succeeded |

RSS is sampled every 5 ms for the measured process. Disk totals sum regular
files, including the catalog and both sidecar generations while overlap is
present; transient WAL peaks can differ. Each clean sweep removed the stale
generation after its query pin ended. Treat storage, timing, and memory values
as host and workload dependent.
