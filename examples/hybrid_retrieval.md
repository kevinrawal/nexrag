# Compare exact retrieval strategies

In a small public SQLite catalog, call `search_exact` with `strategy="lexical"`, `"dense"` or `"hybrid"`. Supply a versioned encoder for dense and hybrid search. An encoder implements `revision` and `encode(text) -> tuple[float, ...]`. The client borrows it and calls it synchronously on a worker. The caller controls its network and data processing behavior.

Document IDs and source labels are matched before ranking. Dense search uses cosine similarity. Hybrid search uses reciprocal rank fusion and keeps both branch ranks in the result. Score semantics differ by strategy. Inspect `underfilled` when fewer than the requested number of results are available.

The managed exact profile uses active passages and checks the publication epoch at handoff. If a writer updates the catalog while a search is in progress, the caller can retry after receiving `ScopeChangedError`. Exact ranking scans at most 1,000 selected passages and 1,048,576 code points per call. By default, every dense or hybrid request encodes the selected passages again.

The lower-level ranker accepts a host-selected snapshot. Its version callback must cover authoritative publication and scope changes. The managed profile supports SQLite. Protected dense and hybrid search require an explicit embedding policy bound by the host to the selected encoder. It approves or replaces each input before dispatch. Scope filters apply before ranking and encoding. Qualified external filtering remains a separate provider contract. See scoped_benchmark.md for the bounded reranker stage.

## Reuse passage vectors in public SQLite catalogs

Supply a `SQLiteVectorProfile` to opt in on either client. Pass your encoder to each dense or hybrid search as usual.

```python
from nexrag import NexRAG, SQLiteVectorProfile

profile = SQLiteVectorProfile(
    encoder_id="my-app/rail-encoder",
    revision=rail_encoder.revision,
    dimensions=384,
    input_transform_id="identity-v1",
    max_entries=10_000,
)
with NexRAG(database="rail.sqlite", vector_profile=profile) as client:
    ranked = client.search_exact("trains to Paris", encoder=rail_encoder)
    removed = client.purge_vectors()
```

Use the same profile only for deterministic encoders with identical input semantics. Change the encoder ID when switching providers or deployments with unrelated revisions. Change the revision when changing weights or behavior, and the transformation ID when changing preprocessing. A revision mismatch at request entry raises `ValueError`. Catalog or encoder changes during the request raise `ScopeChangedError`.

The client looks up vectors for current, filtered passages and encodes any misses. Every nonempty dense or hybrid request encodes the current query. Exact scoring still scans all selected passages and keeps the same capacity limits. Lexical requests and requests with a custom `embedding_policy` bypass the vector store. Protected and in-memory clients reject the profile with `CapabilityError`.

The optional table lives inside the same public catalog file. A publication applies the writer's capacity across profiles, so a lower-capacity writer can evict another profile's entries. Vectors, input hashes and their provenance should receive the same filesystem protection as catalog text, including in backups and SQLite journals. The store excludes source text, queries, query vectors and credentials.

`purge_vectors()` requires an explicit profile and deletes live vector rows across all profiles in the catalog. It returns the deleted row count and is awaitable on `AsyncNexRAG`. SQLite may retain data in free pages, journals and backups. An incompatible or corrupt cache or a storage failure raises `VectorStoreError`, and an invalid new embedding raises `ValueError`. Default clients and 1.0 clients can continue to use the same catalog.

Run the offline demonstration with `uv run python examples/sqlite_vector_reuse.py`. It covers 1,000 passages, reuse in a fresh Python process, a replacement, a deletion, lexical search and purge.

For the separate opt-in dense generation path and region equality, see [indexed retrieval with public SQLite](sqlite_indexed_retrieval.md).
