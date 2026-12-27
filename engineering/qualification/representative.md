# Representative indexed retrieval benchmark (#133)

The benchmark compares a vectorized exact scan, a SQLite FTS5 baseline
and region-partitioned USearch HNSW, with and without duplicate-vector
expansion. It extends the [initial indexed prototype](indexed.md).
It compares backend behavior on one reproducible public fixture.
The [publication prototype](https://github.com/kevinrawal/nexrag/issues/132)
owns the reader/writer, fencing and recovery contract separately.

## Reproduce

Run from the checkout in separate processes with Python 3.12 and SQLite
FTS5. The benchmark pins its direct dependencies in the script. Package
installation can download wheels on a cold cache. These commands generate
all fixture data and embeddings locally and print JSON. Add `--offline`
after `uv run` once the Python runtime and wheels are cached. Temporary
indexes are removed at exit.

```sh
uv run --python 3.12 engineering/qualification/representative.py 10000 > representative-10k.json
uv run --python 3.12 engineering/qualification/representative.py 100000 > representative-100k.json
```

## Corpus and retrieval

[The fixture generator](representative_fixture.py) uses seed 133 and
original public transit text from this repository. It varies handbook,
release-note, runbook, notice and policy passages, subject, local place
and wording. The eight region shares are 48%, 22%, 12%, 8%, 5%, 3%, 1%
and 1%. Each document starts with one occurrence at position zero and
its document ID equals its initial occurrence ID. Replacement allocates
a fresh occurrence key. The fixture includes 24 identical notices in
each region. Ordinary templates can also repeat.

The real text is encoded to signed, L2-normalized, 384-dimensional
float32 word and word-bigram hash vectors with a fixed CRC32 mapping.
This is a local feature encoder with no training weights or external
dataset. Query wording includes aliases and mixed requests with two
different topics. The existing [CLI fixture](../../examples/evaluation_fixture.json)
and the proposed [quality corpus](https://github.com/kevinrawal/nexrag/issues/125)
cover a different outcome. This benchmark reuses the multi-topic and
empty-result shapes from the CLI fixture and does not supply human
relevance, abstention or citation judgments. The query suite covers
all regions, three representative equality filters and an absent
region. There are 48 ordinary queries and 45 mixed queries per
applicable slice. Each deliberate tie case repeats a single query 24
times. Region sets and ranges, source type, revision constraints and
grants are rejected before retrieval. Only all and nonnegative integer
region equality are supported. Unknown region IDs select an empty set.

The dense oracle sorts every eligible score by descending float32 dot
product, followed by ascending occurrence ID. The timed exact scan
scores contiguous eligible rows in one vectorized operation and
partitions at the cutoff, then sorts the remaining contenders. FTS5
uses quoted phrase alternatives, BM25 with global corpus statistics
and occurrence ID order. The region filter applies before LIMIT.
FTS5 agreement with the dense oracle estimates overlap between
different ranking functions. It is outside the ANN gates.

HNSW uses float32 cosine, connectivity 16, build/search expansions
128/96 and one thread. Each eligible region produces up to ten
candidates. Both ANN methods rerank those candidates with the same
dot product and ID order as the exact scan. The expanded variant
also includes each candidate's byte-identical peers within the
eligible region range. This can recover peers the graph omitted
once at least one group member is returned. It gives no guarantee
for unseen groups or equal scores from nonidentical vectors.
Recall divides overlap by the available exact top ten, averaged
over the nonempty queries in each slice. A cutoff tie probe has more
rows with the cutoff score than remaining places. Membership and
order counters compare those tied IDs separately, even on ordinary
queries with incidental ties. JSON includes ordered full-list match
counts and the first different expected/actual list.

Times use the nearest-rank p95, with one warm-up per method per slice.
The methods alternate on each query and use already encoded queries,
resident vectors and a warm SQLite connection. The oracle work,
document generation, encoding, initial builds and publication probe
are outside the individual query timings. The query path returns
IDs only. Sampled RSS is whole-process memory at 5 ms intervals
and phase endpoints. Builds and publication phases retain the
previously constructed backend state in the same process. Short
memory spikes can occur between samples.

## Publication measurement

One same-count replacement affects region 0, the largest shard.
Encode the replacement before starting any backend publication
timer. FTS5 updates the catalog and FTS tables in place in one WAL
transaction. A pinned connection confirms that it still sees the
old snapshot, and a fresh connection checks the new occurrence
and absence of the retired one. The FTS5 disk measurement includes
the database, WAL and shared-memory files.

Exact stores uncompressed arrays and ANN stores serialized graphs
per region. The probe rebuilds the affected region while retaining
the old file, writes the replacement beside it and commits an
isolated SQLite pointer. A fresh connection fetches the pointer,
opens the referenced shard and verifies retrieval of the replacement
and absence of the retired key. The other seven shards are shared.
Dense disk numbers include both shard versions and the pointer file.
The ANN graph file totals cover graph generations only. Exact
reranking uses a separate authoritative vector array in this
experiment. Budget the exact vector files as well if that array is
published with the graph. The expansion lookup is constructed in
memory from those vectors, with its own build time and RSS phase.
This timing probe leaves recovery, fencing and concurrent handoff
to #132. It measures an index-only replacement without payload reads,
sync verification beyond normal SQLite commits, polling delay or
real worker startup.

## Reference results

Windows 11 build 26300, AMD Ryzen 5 5500U, Python 3.12.1,
SQLite 3.43.1, NumPy 2.4.6 and USearch 2.26.6. One fresh measured
process per size. Absolute timings and candidate membership can vary
with host load, native builds and graph construction.

### Query p95 and dense overlap

ANN cells show **p95 ms / recall@10**. FTS5 cells show **p95 ms /
dense top-10 overlap**. Exact p95 is in ms. Every backend returned an
empty list for all 48 absent-region queries at each size. No returned
key was outside the eligible region in any case.

| Rows | Slice | Eligible | Exact | FTS5 | ANN | ANN + expansion |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10k | all | 10,000 | 2.743 | 1.261 / 0.002 | 4.051 / 0.867 | 4.382 / 0.973 |
| 10k | frequent region | 4,800 | 0.851 | 0.696 / 0.019 | 0.640 / 0.713 | 0.532 / 0.798 |
| 10k | medium region | 800 | 0.270 | 0.506 / 0.283 | 0.568 / 0.973 | 0.347 / 0.977 |
| 10k | rare region | 100 | 0.054 | 0.558 / 0.244 | 0.360 / 0.675 | 0.254 / 1.000 |
| 10k | empty region | 0 | 0.008 | 0.221 / - | 0.018 / - | 0.010 / - |
| 10k | mixed | 10,000 | 1.597 | 0.967 / 0.016 | 2.428 / 0.949 | 2.255 / 0.984 |
| 10k | ties all | 10,000 | 1.341 | 0.461 / 1.000 | 1.879 / 0.000 | 2.626 / 1.000 |
| 10k | ties frequent | 4,800 | 0.839 | 0.354 / 1.000 | 0.513 / 0.000 | 0.578 / 1.000 |
| 10k | ties medium | 800 | 0.153 | 0.336 / 1.000 | 0.337 / 0.000 | 0.451 / 1.000 |
| 10k | ties rare | 100 | 0.028 | 0.261 / 1.000 | 0.097 / 0.000 | 0.258 / 1.000 |
| 100k | all | 100,000 | 16.308 | 11.537 / 0.010 | 4.305 / 0.542 | 5.047 / 0.996 |
| 100k | frequent region | 48,000 | 6.581 | 5.247 / 0.010 | 0.670 / 0.498 | 0.677 / 0.727 |
| 100k | medium region | 8,000 | 1.508 | 4.061 / 0.021 | 0.890 / 0.696 | 0.819 / 0.781 |
| 100k | rare region | 1,000 | 0.332 | 3.583 / 0.219 | 0.505 / 0.952 | 0.365 / 0.956 |
| 100k | empty region | 0 | 0.014 | 2.976 / - | 0.169 / - | 0.023 / - |
| 100k | mixed | 100,000 | 18.129 | 11.201 / 0.000 | 5.063 / 0.571 | 5.532 / 1.000 |
| 100k | ties all | 100,000 | 12.868 | 0.853 / 1.000 | 2.893 / 0.000 | 3.890 / 1.000 |
| 100k | ties frequent | 48,000 | 5.896 | 0.638 / 1.000 | 0.577 / 0.000 | 0.340 / 0.000 |
| 100k | ties medium | 8,000 | 1.084 | 0.717 / 1.000 | 0.600 / 0.000 | 0.597 / 1.000 |
| 100k | ties rare | 1,000 | 0.166 | 0.679 / 1.000 | 0.424 / 0.000 | 0.499 / 1.000 |

### Cutoff tie membership and order

Each ANN cell counts the queries with the expected cutoff tie IDs
and their exact order, in that sequence. Exact matched both for all
probes at each size. Incidental ties in the ordinary queries reflect
repeated templates and the feature encoder's finite dimensionality.

| Rows | Slice | Cutoff tie probes | ANN membership / order | Expanded membership / order |
| ---: | --- | ---: | ---: | ---: |
| 10k | all | 43 | 22 / 22 | 34 / 34 |
| 10k | frequent region | 40 | 0 / 0 | 4 / 4 |
| 10k | medium region | 13 | 3 / 3 | 4 / 4 |
| 10k | rare region | 26 | 1 / 1 | 26 / 26 |
| 10k | mixed | 28 | 18 / 18 | 22 / 22 |
| 10k | ties all | 24 | 0 / 0 | 24 / 24 |
| 10k | ties frequent | 24 | 0 / 0 | 24 / 24 |
| 10k | ties medium | 24 | 0 / 0 | 24 / 24 |
| 10k | ties rare | 24 | 0 / 0 | 24 / 24 |
| 100k | all | 48 | 10 / 10 | 46 / 46 |
| 100k | frequent region | 43 | 0 / 0 | 28 / 28 |
| 100k | medium region | 42 | 1 / 1 | 9 / 9 |
| 100k | rare region | 18 | 2 / 2 | 4 / 4 |
| 100k | mixed | 45 | 9 / 9 | 45 / 45 |
| 100k | ties all | 24 | 0 / 0 | 24 / 24 |
| 100k | ties frequent | 24 | 0 / 0 | 0 / 0 |
| 100k | ties medium | 24 | 0 / 0 | 24 / 24 |
| 100k | ties rare | 24 | 0 / 0 | 24 / 24 |

The unexpanded ANN returned none of the oracle's first ten notice IDs in
any deliberate tie slice. Expansion corrected seven of eight slices.
At 100k in the most frequent region, the graph returned no notice
vector, so the expansion never started. In contrast, at 100k the all-region
query could discover the same group elsewhere and expand it across the
eligible regions. FTS5 happened to return the oracle's notice IDs and
order in every deliberate tie query on this fixture.

### Encoding, build and publication

Times are ms. Exact construction in memory uses the encoded array
directly. Initial persistence below includes saving its regional
arrays or the ANN graphs and committing the SQLite pointer.

| Rows | Generate texts | Encode documents | Encode query p95 | Build expansion lookup | Build FTS5 and checkpoint | Build HNSW |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10k | 46.5 | 384.2 | 0.042 | 55.0 | 73.0 | 1235.6 |
| 100k | 155.6 | 4117.5 | 0.040 | 572.2 | 905.1 | 28538.4 |

The duplicate lookup covers 7,547 occurrences at 10k and 87,056 at
100k, including ordinary templates. One replacement encoding was
0.12 ms at 10k and 0.09 ms at 100k.

| Rows | Backend | Initial persist ms | Shard rebuild ms | Stage ms | Commit ms | First verified read ms | Steady disk MB | Overlap disk MB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10k | FTS | - | - | - | 12.3 | 22.4 | 2.45 | 2.48 |
| 10k | exact | 37.6 | 1.3 | 10.2 | 4.8 | 40.5 | 15.45 | 22.86 |
| 10k | ANN | 60.7 | 775.3 | 22.5 | 11.9 | 819.8 | 16.85 | 24.94 |
| 100k | FTS | - | - | - | 2.2 | 11.1 | 25.19 | 25.24 |
| 100k | exact | 260.3 | 22.1 | 130.8 | 5.6 | 266.9 | 154.41 | 228.52 |
| 100k | ANN | 708.2 | 16444.5 | 242.0 | 4.8 | 16711.6 | 168.46 | 249.31 |

The FTS5 commit column includes its incremental index write. If the
reranker also persists the vector arrays, both ANN and array
generations together take 477.84 MB during the 100k replacement, plus
the FTS5 database if the deployment includes it.

| Rows | Sampled peak RSS, MB | Fixture and encode | Expansion lookup | FTS5 build | HNSW build | Query | FTS5 publish | Exact publish | ANN publish |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10k | Whole process | 65.8 | 67.5 | 71.0 | 91.3 | 93.0 | 93.0 | 106.0 | 109.0 |
| 100k | Whole process | 223.9 | 236.4 | 239.8 | 403.5 | 406.9 | 406.1 | 546.1 | 576.2 |

## Backend recommendation

Retain the vectorized exact scan as the dense qualification baseline
and FTS5 as the lexical option. Keep ANN experimental. The proposed
selection gates require at least 0.95 recall@10 and a 25% or larger
p95 improvement over exact in every populated slice, along with
deterministic cutoff membership and order. No ANN variant cleared
them at either size.

At 100k, expanded ANN cut all-region p95 by 69% and mixed p95 by 69%,
with recall of 0.996 and 1.000 respectively. In the frequent and
medium filters recall dropped to 0.727 and 0.781, and in the rare
filter exact was faster. The frequent-region deliberate tie also failed
on every repeat. A 100k largest-region replacement took about 267 ms
to verify with exact and 16.7 s with ANN. These results leave backend
promotion open pending a host-specific latency budget, a quality
fixture with evidence judgments, and the publication recovery review.
