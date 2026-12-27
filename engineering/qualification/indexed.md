# Indexed retrieval experiment (#123)

**Proposed for review, independent of 1.1.0.** Prototype an opt-in, public,
single-host SQLite catalog with incremental FTS5 and immutable USearch HNSW
partitions for read-heavy collections near 100k passages. Start with one
fixed, low-cardinality source grouping and top 10 dense or lexical queries.
Keep the [bounded exact API](../../examples/benchmark_exact.md) and its
capacity checks unchanged. Neither its lexical scoring nor its per-request
document encoding is the baseline timed here.

At 100k the graph cut full dense p95 from 5.96 to 2.64 ms against an
already encoded in-memory scan, but took 19 s to build. At 10k the scan
won by over 4x at p95. A filtered 100k query saved only 0.12 ms at p95.
Do not assume a size crossover between these two points. Consider ANN
only where repeated target-host measurements beat a vectorized scan by
at least 25% at p95 on the intended query mix, recall@10 is at least
0.95 **per slice** on representative embeddings, and overlapping generations
fit the host's memory and storage budgets. Require zero filter or stale
disclosures, deterministic tie handling and verified recovery. These are
proposed gates. This synthetic run alone cannot qualify a deployment.

## Reproduce

Run from the checkout in fresh processes with SQLite FTS5. The script pins
its own direct dependencies. Only initial package resolution needs network
access. Temporary files are removed on exit.

```sh
uv run --python 3.12 engineering/qualification/indexed.py 10000
uv run --python 3.12 engineering/qualification/indexed.py 100000
```

[The workload](indexed.py) emits JSON. Seed 123 generates six-token public
timetable passages, one per head, 100 routes and eight regions (ID modulo
eight). IDs 0 through 7 share a separate route, text and vector. Every third
ordinary ID repeats its route. The FTS5 control mirrors the catalog's
literal MATCH, passage/head joins and rank ordering with integer keys and
one position. Region equality applies before LIMIT, with global BM25
statistics. For this single-term, fixed-length corpus, exact lexical order
is matching rows by descending frequency then ascending ID.

Synthetic 96-dimensional float32 unit vectors use Gaussian route centers
plus independent noise (scale 0.8). Mixed queries normalize sums of adjacent
query pairs. Dense truth exhaustively scores eligible vectors by dot product
with ID tie breaks. Scan timings include top-k selection on preselected
arrays. Mixed truth uses full sorting and is excluded from scan timings.
USearch uses cosine, connectivity 16, build/search expansions 128/96 and
one thread. Each eligible region returns up to ten neighbors, merged by
distance then ID. Region 3 selects one eighth of the rows. Region 8 selects
none. This physical separation limits fan-out here but scales poorly with
arbitrary or overlapping grants.

## One reference run

Windows 11 build 26300, Python 3.12.1, SQLite 3.43.1, NumPy 2.4.6,
USearch 2.26.6. Times in ms are median / nearest-rank p95. Each index
gets one warm-up per case. All, region and mixed use 100 distinct queries
each. Ties repeats one query 20 times and empty uses 20 routes. Queries
return IDs only. No SDK, payload reads, policy, remote calls or encoder time
is included in index timings.

| Rows | Case | FTS5 | Dense scan | HNSW | HNSW recall@10 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10k | All | .206 / .228 | .196 / .322 | 1.179 / 1.338 | 1 |
| 10k | Region | .146 / .229 | .026 / .060 | .079 / .096 | 1 |
| 10k | Ties | .118 / .132 | .193 / .327 | 1.183 / 1.629 | 1 |
| 10k | Empty | .117 / .149 | .008 / .010 | .001 / .001 | n/a |
| 10k | Mixed | - | - | 1.221 / 1.685 | 1 |
| 100k | All | 1.252 / 1.548 | 3.468 / 5.962 | 2.218 / 2.638 | 1 |
| 100k | Region | 1.201 / 1.693 | .608 / .780 | .474 / .664 | 1 |
| 100k | Ties | .207 / .424 | 6.200 / 10.316 | 4.433 / 5.002 | 1 |
| 100k | Empty | .545 / .754 | .008 / .020 | .001 / .001 | n/a |
| 100k | Mixed | - | - | 2.506 / 4.076 | .971 |

Recall averages ID overlap divided by the available exact top-k count
per nonempty query. FTS5 matched every ordered oracle list (including
eight tied hits and empty lists). HNSW matched 85 of 100 mixed lists
at 100k and every other list. Synthetic recall measures approximation,
not relevance. Hardware, caches, native builds and graph construction
can change results.

| Rows | Document encoding ms | Single query encoding p50 / p95 ms | Build ms FTS / HNSW | Disk bytes FTS / HNSW | Process RSS MB fixture / +FTS / +HNSW |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10k | 38.52 | .041 / .068 | 77 / 738 | 1,277,952 / 5,316,800 | 50.5 / 53.5 / 62.7 |
| 100k | 192.36 | .042 / .063 | 816 / 19,198 | 13,799,424 / 53,259,488 | 87.5 / 90.0 / 157.7 |

Encoding measures vector synthesis (103 single queries, separate mixing
cost in JSON). RSS snapshots are cumulative after each build, including
runtime and retained allocations, without peak tracing. Disk measures a
committed reduced SQLite database and serialized graph files before
mutations. Graph build excludes serialization. Budget separately for
payloads, manifests, scratch space, page caches and each worker.

| Rows | FTS insert / replace / delete ms | HNSW insert / replace / delete ms |
| ---: | ---: | ---: |
| 10k | 5.69 / 6.18 / 5.24 | 1.75 / 2.70 / 1.30 |
| 100k | 6.83 / 6.88 / 6.84 | 4.99 / 9.32 / 5.03 |

Each is one elapsed observation from mutation start through immediate
same-process search. A fresh key must rank first for its new probe and
disappear from the old probe's top ten after replacement or deletion.
SQLite commits on the same connection. Graph edits are in memory. This
probe cannot establish durability, cross-worker freshness or the time to
publish a rebuilt partition.

## Publication and failure contract for review

1. Keep SQLite authoritative. In one transaction check the expected
   revision and writer fence, publish heads or tombstones, maintain FTS
   membership, advance the epoch and enqueue changed partitions. This
   avoids the process-local TTL invalidation problem in #50. Every reader
   resolves the current epoch from SQLite, even on cache hits.
2. Build immutable files from a pinned snapshot. Bind the manifest to
   store incarnation, collection, epoch, schema, encoder revision, dimension,
   metric, partition map and exact occurrence membership (document,
   revision, position). Rebuild both affected partitions on a move. Flush
   files, verify checksums and exact readback, then atomically swap the
   manifest pointer in SQLite only if the fence and source epoch still
   match. Keep old files until readers release their pins.
3. Reject lagging or incompatible generations. During rebuild serve
   explicitly requested lexical reads against committed SQLite. Dense
   reads fail closed unless an explicitly allowed exact path fits its
   limits. A crash before swap leaves unreferenced files for collection.
   On restart or restore verify incarnation, manifest and membership,
   quarantine damaged files and rebuild from current heads. Never accept
   equal counts alone or silently revert to an older generation.
4. Intersect supported filters before ranking on both branches. Reject
   unsupported constraints. Resolve opaque candidates against pinned
   membership before fetching payloads and recheck live authority before
   disclosure. Discard stale results. Bound refill by deadline and candidate
   budget, report incomplete work as partial and distinguish exhausted
   eligible sets. Use stable occurrence tie breaks. Future hybrid work
   must verify common predicates and deterministic RRF (#71).
5. Exclude protected data, external providers and remote reranking.
   Global FTS statistics and public graph files are unsuitable for scoped
   disclosure. Future qualification needs approved storage and encoders,
   policy-equivalent pre-ranking isolation, fresh authorization before
   outbound calls and delivery, and sanitized payload audits under
   [ADR 03](../architecture/03-retrieval.md). Shared providers require
   independent readiness, fencing, migration and restore evidence (#70).

## Proposed tickets after review

- Implement SQLite generation manifests, crash recovery and multi-worker
  visibility tests with same-count replacement, delete and restore faults.
- Prototype the optional partitioned backend and measure rebuild lag,
  concurrent RSS, tie cutoffs and quality on realistic public embeddings.
- Qualify common filters, underfill and fusion separately before considering
  scoped or provider-backed profiles.
