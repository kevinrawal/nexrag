# Public SQLite passage vector reuse

Issue [#106](https://github.com/kevinrawal/nexrag/issues/106) defines the private
contract and separates exact search from transaction management. Persistence
lands in [#107](https://github.com/kevinrawal/nexrag/issues/107) and client opt-in
lands in [#108](https://github.com/kevinrawal/nexrag/issues/108).

## Client API for #108

Add the keyword-only parameter `vector_profile: SQLiteVectorProfile | None = None`
to `NexRAG` and `AsyncNexRAG`. Export the existing private profile type through the
1.0 SDK's public facades. Keep the encoder argument on `search_exact`. A proposed
call after #108 lands is:

```python
from nexrag import NexRAG, SQLiteVectorProfile

profile = SQLiteVectorProfile(
    encoder_id="my-app/rail-encoder",
    revision="weights-2026-01",
    dimensions=384,
    input_transform_id="identity-v1",
    max_entries=10_000,
)
with NexRAG(database="rail.sqlite", vector_profile=profile) as client:
    ranked = client.search_exact("trains to Paris", encoder=rail_encoder)
    removed = client.purge_vectors()
```

`NexRAG.purge_vectors(self) -> int` and
`AsyncNexRAG.purge_vectors(self) -> int` (async) clear the whole catalog's vector
store across profiles and return the number of deleted rows. Require the explicit
profile to purge through the client. Reject vector profiles for in-memory or
protected clients with `CapabilityError`. Lexical requests and dense/hybrid
requests with any custom `embedding_policy` follow their existing uncached paths,
including requests made by a profile-configured client. In particular they do
not initialize, read or write vector storage. Open the optional schema lazily
on the first eligible lookup, publication, or explicit purge.

The caller attests that one encoder ID, revision and transformation ID denote
stable semantics and deterministic vectors for identical approved inputs. Change
the ID when switching providers or deployments with unrelated revision spaces,
the revision when changing weights or encoder behavior, and the transformation
ID when changing encoder-side preprocessing. The supplied encoder's revision
must match the profile on every eligible request. A mismatch at entry raises
`ValueError`. A change during a request raises `ScopeChangedError`. The existing
`Encoder` protocol stays unchanged. A revision string on its own never enables
reuse. NexRAG passes catalog text as recorded; the transformation ID also covers
preprocessing the encoder performs internally. The profile adds no text callback.

## Identity, eligibility and sequencing

`_exact_search.search_exact` runs on an `ExactSnapshot` from
`_catalog.Catalog._exact_snapshot(document_ids, allowed, source)`. This method
selects current heads and their passages using the document filter, source filter
and, for protected catalogs, ownership and the retrieval grant. It checks the
existing limits of 1,000 selected passages and 1,048,576 code points, then
closes its read transaction with the snapshot. `ExactSnapshot.version` is a
`_vector_reuse.CatalogVersion(incarnation: str, epoch: int)`.

For an eligible dense/hybrid request, derive each key using
`VectorKey.from_passage(catalog_id, item, profile, approved_text)`. The catalog
ID is the persisted `meta.incarnation`, the passage identity is the document
ID, active revision and position, and the key includes the encoder ID, encoder
revision, dimensions and transformation ID. The approved input identity is
the SHA-256 digest of the exact UTF-8 text passed to the encoder. For this
profile, that text is the filtered passage body. The epoch is a freshness
precondition, separate from the key so writes to unrelated documents preserve
hits for unchanged evidence. The catalog file physically isolates storage even
when a database is copied, and a newly initialized replacement gets a new
incarnation.

Lookup only the keys for selected passages, validate every hit, encode misses
and keep vectors in memory for ranking. Always encode the current query when the
eligible dense/hybrid snapshot is nonempty. Validate the query and every new
passage vector against the configured dimensions and exact ranking's finite,
nonzero-norm rules. Queries and query vectors never enter the store. Rank using
the existing lexical, cosine and reciprocal-rank fusion code and the current
snapshot's authoritative evidence. With cache activity, complete ranking
before publishing misses so encoder or ranking failure cannot publish a partial
batch. Publish only under the original catalog incarnation and epoch. Recheck
the catalog version and encoder at handoff, including after publication. Empty
results still need the existing freshness check. The managed path still scans
every eligible passage and computes exact scores.

Protected grants are checked at selection and the scope snapshot, including its
grant and namespace epoch, is revalidated before disclosure and at handoff.
Preserve the existing per-input `embed` authorization checks around the
disclosure callback and the current denial behavior. For public custom
disclosure policies, preserve approval and freshness checks before encoding.
Neither path may call any vector store method. Catalog and encoder checks apply
even when every passage is a hit.

## Store integration for #107 and #108

`nexrag.v1._vector_reuse` defines the contract and shared validation. The test
double lives in `tests/unit/test_v1_vector_contract.py`. The production
implementation belongs in `nexrag.v1._sqlite_vectors` and should implement:

```python
class SQLiteVectorStore:
    def __init__(
        self,
        transaction: Callable[[bool], AbstractContextManager[sqlite3.Connection]],
    ) -> None: ...

    def lookup(
        self, version: CatalogVersion, keys: tuple[VectorKey, ...]
    ) -> Mapping[VectorKey, Vector]: ...

    def publish(
        self, version: CatalogVersion, entries: Mapping[VectorKey, Vector], *, max_entries: int
    ) -> None: ...

    def purge(self, catalog_id: str) -> int: ...
```

The adapter in #108 supplies
`lambda write: catalog._transaction(write=write)` for the same public catalog.
The callback checks compatible catalog metadata and the open client's catalog
incarnation. The store checks that its transaction sees the requested catalog
identity and, for lookup and publication, the requested epoch. Use
`Catalog._exact_version(db) -> CatalogVersion` or the same
`SELECT incarnation, epoch FROM meta` within the existing transaction.
`Catalog._current_exact_version() -> CatalogVersion` opens a short read
transaction for a standalone handoff check. The store owns its own short
transaction scopes via the callback; encoder calls always happen after a read
transaction closes and before any publication transaction starts.

Use a versioned optional table named `vector_cache_v1` in the public catalog file.
Verify the auxiliary schema before operating on it. Leave the base catalog
application ID, user version, tables and migration path alone, so 1.0 clients
can still open, read and write the file. Skip cache table creation for an
unconfigured client. Treat an unknown/incompatible auxiliary schema as a
`VectorStoreError` and leave the existing data intact. Existing clients can
modify heads without touching the cache because every reuse checks live revision
and input identity.

Store key fields and vectors with binary64 fidelity. Validate the exact key on
a hit and call `validate_vector(vector, dimensions) -> None` on read and write.
A missing key is omitted from the lookup mapping. Raise `VectorStoreError`
for corrupt requested rows, incompatible storage and operational failures,
including busy timeouts. Treat catalog staleness as `ScopeChangedError` and
propagate catalog replacement errors. Do not silently switch to uncached
ranking after an opted-in storage failure. Wrong new vector dimensions or
values are encoder contract errors and raise `ValueError`. The base catalog
remains authoritative and its document operations can run independently.

Publication uses a single write transaction to check the incarnation, epoch,
live document revision, position and approved input digest, then upsert and
evict. Reject the batch on any stale identity, even if other entries are
current. Serializing that validation with document writes prevents an older
encoder invocation from republishing a removed revision. Concurrent writers
with the same valid key may replace an identical vector. A crash or failed
publication rolls back the entire batch and any eviction in its transaction.

Delete entries for retired revisions and enforce `max_entries` across all
profiles in that catalog as part of publication, with a deterministic eviction
order. Use publication recency rather than writes on each lookup. Keep the
number of existing rows plus incoming batch bounded by the configured limits
and the exact search budget. A lower-capacity writer can evict vectors stored
by a higher-capacity writer. A capacity below corpus size may yield partial
reuse. Stale rows remaining after a default client's write cannot hit and are
reclaimed by later opted-in publication or purge. Purge serializes with
publication. A still-current search can refill a purged entry in a later
transaction. SQLite may keep freed pages available for reallocation.

Vector storage contains provenance and embeddings, including hashes of inputs.
Treat it and its SQLite WAL, journal, backups and copies as sensitive catalog
data. Restrict access with the same filesystem controls as the catalog.
Embeddings and hashes can reveal information about text. Store no source text,
query, credential or external provider response metadata. Purge deletes live
rows and does not guarantee erasure from free pages, WAL files or backups.
Rollback to 1.0 needs no migration and leaves the optional data present.
Applications that want to remove live vector rows should purge before rollback.

## Offline verification for #106

Run from the repository root:

```sh
uv sync --extra dev
uv run pytest -q tests/unit/test_v1_{catalog,hybrid,protected,access,state,exact_search,vector_contract}.py
uv run pytest -q tests/unit/test_v1_exact_search.py::test_default_exact_search_keeps_filtered_rows_and_encoder_call_counts
uv run mypy src/nexrag
```

The standalone regression is a reproducible default-path demo using two
eligible passages and one excluded by source. Two hybrid calls each encode both
eligible passages and the query, returning the same evidence and branch ranks.
An empty filtered search and a lexical search make zero further encoder calls.
A second regression writes from another client during query encoding and
checks that the write succeeds and the stale search fails before handoff.

On Python 3.12.14 the targeted suite passed all 97 tests and the standalone
demo passed. The full unit suite (`uv run pytest -q tests/unit`) passed 677 tests
with 49 skipped. Mypy passed for 132 source files. The broader
`uv run pytest -q -m 'not integration'` command still collected legacy integration
tests and reported 15 fixture errors because the optional `chromadb` package
was absent. No external services or paid APIs were used.
