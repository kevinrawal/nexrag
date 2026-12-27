# Indexed retrieval experiment (#123)

**Proposed for review, independent of 1.1.0.** Prototype an opt-in, public,
single-host SQLite catalog with incremental FTS5 and immutable USearch HNSW
partitions for read-heavy collections near 100k passages. Start with one
fixed, low-cardinality source grouping and top 10 dense or lexical queries.
Keep the [bounded exact API](../../examples/benchmark_exact.md) and its
capacity checks unchanged. Neither its lexical scoring nor its per-request
document encoding is the baseline timed here.

At 100k the graph cut full dense p95 from 7.07 to 4.63 ms against an
already encoded in-memory scan and mixed p95 from 6.86 to 3.33 ms, but
took 18.5 s to build. At 10k the scan won on both workloads. The graph
failed the filtered cutoff tie probe at both sizes. Keep this profile
experimental until it can preserve the required ID ordering.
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
eight). IDs 0 through 7 and the first 16 IDs in region 3
share a separate route, text and vector (23 unique IDs in total). Every third
ordinary ID repeats its route. The FTS5 control mirrors the catalog's
literal MATCH, passage/head joins and rank ordering with integer keys and
one position. Region equality applies before LIMIT, with global BM25
statistics. For this single-term, fixed-length corpus, exact lexical order
is matching rows by descending frequency then ascending ID.

Synthetic 96-dimensional float32 unit vectors use Gaussian route centers
plus independent noise (scale 0.8). Mixed queries normalize sums of adjacent
query pairs. Dense truth exhaustively scores eligible vectors by dot product
with ID tie breaks. Scan timings include top-k selection on preselected
arrays. Mixed queries use the same timed top-k scan.
USearch uses cosine, connectivity 16, build/search expansions 128/96 and
one thread. Each eligible region returns up to ten neighbors, merged by
distance then ID. Region 3 selects one eighth of the rows. Region 8 selects
none. This physical separation limits fan-out here but scales poorly with
arbitrary or overlapping grants.

## One reference run

Windows 11 build 26300, Python 3.12.1, SQLite 3.43.1, NumPy 2.4.6,
USearch 2.26.6. Times in ms are median / nearest-rank p95. Each index
gets one warm-up per case. All, region and mixed use 100 distinct queries
each. Ties (all regions) and cutoff (region 3) each repeat the
same tie query 20 times. Empty uses 20 routes. Queries
return IDs only. No SDK, payload reads, policy, remote calls or encoder time
is included in index timings.

| Rows | Case | FTS5 | Dense scan | HNSW | HNSW recall@10 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10k | All | 0.271 / 0.647 | 0.564 / 1.089 | 1.413 / 2.143 | 1.0 |
| 10k | Region | 0.209 / 0.499 | 0.035 / 0.054 | 0.088 / 0.142 | 1.0 |
| 10k | Ties | 0.147 / 0.232 | 0.511 / 1.283 | 1.322 / 1.576 | 0.7 |
| 10k | Cutoff | 0.132 / 0.180 | 0.025 / 0.030 | 0.060 / 0.072 | 0.4 |
| 10k | Empty | 0.116 / 0.138 | 0.007 / 0.010 | 0.001 / 0.001 | n/a |
| 10k | Mixed | - | 0.267 / 0.518 | 2.071 / 3.476 | 1.0 |
| 100k | All | 1.225 / 1.938 | 3.585 / 7.067 | 2.578 / 4.634 | 1.0 |
| 100k | Region | 0.972 / 2.064 | 0.330 / 0.726 | 0.139 / 0.220 | 1.0 |
| 100k | Ties | 0.153 / 0.171 | 3.618 / 6.835 | 3.097 / 4.378 | 1.0 |
| 100k | Cutoff | 0.163 / 0.354 | 0.332 / 0.476 | 0.089 / 0.107 | 0.9 |
| 100k | Empty | 0.354 / 0.419 | 0.008 / 0.011 | 0.001 / 0.001 | n/a |
| 100k | Mixed | - | 4.641 / 6.864 | 2.491 / 3.335 | 0.971 |

Recall averages ID overlap divided by the available exact top-k count
per nonempty query. FTS5 matched every ordered list including empties.
HNSW matched 85 of 100 mixed lists at 100k. It missed the ID oracle on
all 20 cutoff repeats at both sizes and all 20 global tie repeats at 10k.
Every other list matched. JSON includes the first disagreement per case.

For example, the cutoff oracle selects IDs 3, 11, 19, 27, 35, 43, 51,
59, 67 and 75. At 100k HNSW returned 83 instead of 27. At 10k it omitted
the first six and included 83, 91, 99, 107, 115 and 123. All have the same
score. Sorting ten returned IDs cannot recover excluded members. Test
explicit tie-group expansion or an authorized exhaustive fallback before
promotion. Oversampling alone gives no guarantee. Synthetic recall measures
approximation, not relevance. Hardware, caches, native builds and graph
construction can change results.

| Rows | Document encoding ms | Single query encoding p50 / p95 ms | Build ms FTS / HNSW | Disk bytes FTS / HNSW | Process RSS MB fixture / +FTS / +HNSW |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10k | 84.89 | .066 / .095 | 122 / 953 | 1,277,952 / 5,316,800 | 50.6 / 53.5 / 62.8 |
| 100k | 199.89 | .043 / .067 | 727 / 18,487 | 13,799,424 / 53,259,488 | 87.5 / 90.1 / 157.8 |

Encoding measures vector synthesis (103 single queries, separate mixing
cost in JSON). RSS snapshots are cumulative after each build, including
runtime and retained allocations, without peak tracing. Disk measures a
committed reduced SQLite database and serialized graph files before
mutations. Graph build excludes serialization. Budget separately for
payloads, manifests, scratch space, page caches and each worker.

| Rows | FTS insert / replace / delete ms | HNSW insert / replace / delete ms |
| ---: | ---: | ---: |
| 10k | 14.01 / 6.90 / 8.05 | 2.27 / 4.01 / 1.94 |
| 100k | 7.31 / 8.15 / 5.40 | 3.43 / 9.52 / 3.43 |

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
