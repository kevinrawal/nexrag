# Benchmark public SQLite exact retrieval

Run from a NexRAG checkout with Python 3.12 or newer. The benchmark exercises the public `NexRAG.search_exact` API with generated timetable passages and a deterministic, two-dimensional counting encoder. It uses local SQLite and requires no provider credentials or network calls from NexRAG.

```sh
uv run --locked python examples/benchmark_exact.py \
  --catalog-dir /tmp/nexrag-exact-fixtures --output /tmp/exact-v1.json
uv run --locked --extra dev pytest tests/unit/test_benchmark_exact.py
```

The default seed is 105 and the default warm sample count is 10 per case and strategy. Use `--seed` and `--samples` to set them explicitly. Omit `--output` to write JSON to stdout. Omit `--catalog-dir` to use temporary SQLite files that are removed at exit.

Each 10-, 100- and 1,000-passage catalog has one short passage per document and one update. Each strategy searches the full catalog with tied scores, an intersection of source and document ID filters, and an empty selection. The first query uses a newly opened client. The warm samples repeat the identical request on that client. The test checks the 1.0 encoding cost for every size, strategy and case. Lexical and empty selections make zero calls. A nonempty dense or hybrid search makes one query call and one document call for each eligible passage on every repeat. A separate 1,001-passage catalog records whether each unfiltered strategy raises `CapacityError` and how many calls it makes.

The JSON includes the Git commit, Python, NexRAG, SQLite and platform versions, seed, encoder revision and dimensions, sample counts, ordered evidence identities and revisions, passage positions, scores and branch ranks. It excludes query and document bodies. Setup covers opening and populating the catalog, including its revision update. A replay runs the same idempotent writes, so compare setup timings within the same setup mode. Cold means the client's first query and excludes client construction. OS page caches are left in place. The report gives median p50, nearest-rank p95, maximum traced Python allocations and separate aggregate query and document encoding counts for each phase. Setup and cold each use one sample. Timings include Python allocation tracing overhead. Peak allocation counts exclude native SQLite allocations. Disk bytes include the SQLite database and any WAL or shared-memory sidecars present after clients close.

## Compare rankings on the same catalog

Keep the fixture directory with the report. A fresh catalog recreates the synthetic content but generates new document IDs and revisions. Rerun with the same directory and seed to preserve the literal identities and tie ordering. The benchmark also independently derives the expected ranking and scores from the fixture and checks that every repeat agrees.

```sh
uv run --locked python examples/benchmark_exact.py \
  --catalog-dir /tmp/nexrag-exact-fixtures --output /tmp/exact-replay.json
jq -S '[.catalogs[] | {passages, measurements: [.measurements[] |
  {scenario, strategy, eligible_passages, ordered_hits}]}]' /tmp/exact-v1.json > /tmp/ranks-v1.json
jq -S '[.catalogs[] | {passages, measurements: [.measurements[] |
  {scenario, strategy, eligible_passages, ordered_hits}]}]' /tmp/exact-replay.json > /tmp/ranks-replay.json
diff -u /tmp/ranks-v1.json /tmp/ranks-replay.json
```

Use the JSON to compare performance on the same machine. The test suite uses encoding counts and rankings as assertions. Latency and memory can vary with host load, runtimes, SQLite builds and the fixture encoder's cost.

## Reference run

One Linux x86-64 run at `033e166` with Python 3.12.14, SQLite 3.53.1 and NexRAG 1.0.0 used seed 105 and 10 warm samples per case. Each timing cell gives cold, warm p50 and warm p95 in milliseconds for the full catalog. The disk column reports bytes.

| Passages | Setup ms | Disk bytes | Lexical ms | Dense ms | Hybrid ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 65.58 | 61,440 | 4.13 / 2.31 / 2.93 | 5.09 / 3.43 / 7.66 | 5.41 / 3.06 / 3.88 |
| 100 | 787.06 | 102,400 | 13.28 / 4.24 / 5.18 | 8.00 / 5.97 / 6.47 | 11.73 / 9.41 / 11.94 |
| 1,000 | 4,914.50 | 675,840 | 38.14 / 33.92 / 79.63 | 56.54 / 42.80 / 59.66 | 64.53 / 67.11 / 92.54 |

At 1,000 passages, warm peak traced allocations were 627,327 bytes for lexical, 774,179 for dense and 818,887 for hybrid. Both dense and hybrid made 1 query call and 1,000 document calls on the cold request and 10 query calls and 10,000 document calls across their warm samples. Their filtered requests each encoded 333 documents and one query. All three unfiltered strategies raised `CapacityError` at 1,001 passages before encoding.
