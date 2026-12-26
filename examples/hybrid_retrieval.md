# Compare exact retrieval strategies

In a small public SQLite catalog, call `search_exact` with `strategy="lexical"`, `"dense"` or `"hybrid"`. Supply a versioned encoder for dense and hybrid search. An encoder implements `revision` and `encode(text) -> tuple[float, ...]`. The client borrows it and calls it synchronously on a worker. The caller controls its network and data processing behavior.

Document IDs and source labels are matched before ranking. Dense search uses cosine similarity. Hybrid search uses reciprocal rank fusion and keeps both branch ranks in the result. Score semantics differ by strategy. Inspect `underfilled` when fewer than the requested number of results are available.

The managed exact profile uses active passages and checks the publication epoch at handoff. If a writer updates the catalog while a search is in progress, the caller can retry after receiving `ScopeChangedError`. The transform processes at most 1,000 passages and 1,048,576 code points per call. Every dense request encodes the selected corpus again, so this profile suits benchmarks, tests and small public workloads.

The lower-level ranker accepts a host-selected snapshot. Its version callback must cover authoritative publication and scope changes. The managed profile supports SQLite. Protected dense and hybrid search require an explicit embedding policy bound by the host to the selected encoder. It approves or replaces each input before dispatch. Scope filters apply before ranking and encoding. Qualified external filtering remains a separate provider contract. See scoped_benchmark.md for the bounded reranker stage.
