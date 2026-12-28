# Opt in to indexed retrieval with public SQLite

Use `index_profile=SQLiteIndexProfile(encoder_id, revision, dimensions)` with
an existing public SQLite catalog. The optional `indexed` extra supplies NumPy
for dense build and search. Both clients expose the same methods. Await them
with `AsyncNexRAG`. The clients also accept `vector_profile` for the separate
bounded `search_exact()` vector cache.

For edit batching, rebuild, cleanup, and restore procedures, see [Operate public SQLite dense retrieval](sqlite_indexed_operations.md).

```python
from nexrag import NexRAG, Region, SQLiteIndexProfile

class TimetableEncoder:
    revision = "v1"

    def encode(self, text: str) -> tuple[float, ...]:
        return (1.0, 0.0) if "tram" in text.lower() else (0.0, 1.0)

encoder = TimetableEncoder()
profile = SQLiteIndexProfile("examples/timetable", encoder.revision, dimensions=2)

with NexRAG(database="transit.sqlite", index_profile=profile) as client:
    client.ingest("Hill tram timetable", region=Region(4), operation_key="hill")
    snapshot = client.build_index(encoder)
    dense = client.search_indexed("tram", encoder=encoder, region=Region(4))
    lexical = client.search_indexed("tram", strategy="lexical")
    for hit in dense.result.evidence:
        print(hit.document_id, hit.revision, hit.position, hit.text)
```

* `build_index(encoder)` returns the catalog version, generation identifier,
  passage count, and profile. One dense generation is active per catalog.
  Give each encoder and revision a stable identity and return a tuple of
  finite numbers with the declared dimensions and a nonzero norm.
* `search_indexed()` defaults to dense float32 cosine over all passages.
  `Region(n)` selects one nonnegative signed 64-bit region before ranking.
  A valid absent region returns zero matches. `top_k` defaults to 5 and accepts
  integers from 1 through 100. Ties order by document ID, revision and
  passage position. The result pairs SQLite evidence with one-based branch
  ranks. Each request has its own trace ID.
* `ingest()`, `ingest_source()` and `update()` accept `region=Region(n)` with
  this profile. New documents with an omitted region are unassigned. Edits
  with an omitted region retain the existing assignment. All-region dense
  searches include unassigned passages. The region is application metadata
  for selecting public data.
* `strategy="lexical"` uses committed SQLite FTS5 evidence even while a dense
  generation is unavailable. It ignores the encoder argument. A region,
  `strategy="hybrid"`, or an unknown strategy raises `ValueError` before
  running SQL. The method accepts only the `region` filter. Supplying an
  unknown keyword such as `source` or `document_ids` raises `TypeError`.
* `retrieve()` keeps its lexical default. `search_exact()` keeps its hybrid
  default and its ceiling of 1,000 selected passages. An unsupported
  `index_profile` or a client lacking the public SQLite capability raises
  `CapabilityError`. A dense request whose profile differs from the
  published generation raises `IndexUnavailable`.

## Rebuild and restore

Committed changes through either client, including clients without
`index_profile`, invalidate the previous dense generation. After an edit or
deletion, or if publication is interrupted before a current generation is
ready, dense search raises `IndexUnavailable`. Rebuild from the SQLite catalog
with `build_index(encoder)` and rerun the query. Call `cleanup_index()` to remove
superseded files. It returns `False` while another client pins a generation.

Use one trusted local filesystem with SQLite locking for the catalog and its
`<catalog>.nexrag-index/` directory. For offline restore, stop all clients,
restore a consistent SQLite backup, open one client with the desired profile
and call `reset_index_after_restore()`, `build_index(encoder)` and
`cleanup_index()` before restarting the other clients. The first query on a
new reader verifies the published generation. Warm reads keep a verified
generation in memory and recheck current SQLite state before returning
evidence.

## Run from an installed wheel

From the repository root on POSIX, build a candidate wheel and install it in
a new environment outside the source tree. On Windows, use
`Scripts/python.exe` in place of `bin/python`.

```sh
uv build --force-pep517 --wheel --out-dir ../nexrag-indexed-wheel
uv venv --python 3.12 ../nexrag-indexed-wheel/runtime
uv pip install --python ../nexrag-indexed-wheel/runtime/bin/python \
  '../nexrag-indexed-wheel/nexrag-1.1.0-py3-none-any.whl[indexed]' \
  numpy==2.4.6 psutil==7.2.2
../nexrag-indexed-wheel/runtime/bin/python -I examples/sqlite_indexed_retrieval.py
```

The demo ingests public notices, builds the index and compares ordered sync
evidence with an async reader in a fresh isolated Python process. An ordinary
second client then edits the catalog. A publisher exits during an attempted
rebuild and the read raises `IndexUnavailable` until a successful build.
After deletion and rebuild, the previously populated region returns no
evidence. The script generates all data locally and uses a temporary catalog.

## Representative measurements

Run the two sizes in separate fresh Python processes using the installed wheel.

```sh
../nexrag-indexed-wheel/runtime/bin/python -m examples.benchmark_indexed_sdk 10000
../nexrag-indexed-wheel/runtime/bin/python -m examples.benchmark_indexed_sdk 100000
```

The [SDK driver](benchmark_indexed_sdk.py) reuses the private qualification
seeder to prepare the #133 text and regions with stable document IDs. The
timed path calls the installed sync client and includes query encoding,
ranking, SQLite validation and returned evidence. The FTS5 row uses the
public tokenizer and BM25. The #133 experiment measured ranking with
pre-encoded queries and IDs as results. See the
[representative fixture and backend measurements](../engineering/qualification/representative.md)
and the [publication and storage measurements](../engineering/qualification/indexed_storage.md).

The first-read duration includes client initialization and generation
verification. The process has just built the index, so its OS disk cache can
be warm. The warm p95 uses nearest rank after one untimed request per slice.
The 48-query ordinary slices, 45 mixed queries and 24 runs per tie slice
request up to ten results. The driver checks all tie lists and region
memberships. RSS is sampled from the whole process every 5 ms and at phase
endpoints. Disk totals include the catalog and index files after build.
Fixture setup and receipt history are outside these measurements.

One run per size on Windows 11 build 26300 with an AMD Ryzen 5 5500U,
CPython 3.12.1, SQLite 3.43.1 and NumPy 2.4.6. Times and resident memory
vary with the host and workload.

| Query slice | 10,000 p95 (ms) | 100,000 p95 (ms) |
| --- | ---: | ---: |
| Dense, all | 20.1 | 35.3 |
| Dense, region 0 | 15.9 | 29.3 |
| Dense, region 3 | 15.5 | 17.6 |
| Dense, region 7 | 17.0 | 15.6 |
| Dense, absent region 8 | 12.8 | 41.7 |
| Dense, mixed requests | 20.1 | 46.2 |
| Dense, ties across all regions | 19.3 | 45.2 |
| Dense, ties in region 0 | 60.8 | 29.7 |
| Dense, ties in region 3 | 19.0 | 18.5 |
| Dense, ties in region 7 | 16.2 | 21.2 |
| FTS5, all | 32.8 | 293.7 |

| Passages | Initial build (s) | First verified read (ms) | Build RSS (MB) | Read RSS (MB) | Catalog (MB) | Catalog and index (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 2.50 | 174 | 62.9 | 76.0 | 6.8 | 22.1 |
| 100,000 | 26.45 | 1593 | 102.1 | 244.5 | 69.0 | 222.6 |

One MB is one million bytes. The largest measured workload used 100,000 passages
with 384 dimensions. During rebuilds, the previous generation can remain on
disk until cleanup. See the storage measurements above for two-generation
overlap.

The release evaluates relevance, abstention and citation evidence in
[the offline quality qualification](https://github.com/kevinrawal/nexrag/issues/125).
