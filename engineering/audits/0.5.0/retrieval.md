# Retrieval, policy and answer quality

**Scope.** Paths start at `src/nexrag/`. Observations use synchronous pipelines with in-memory Chroma, synthetic labels, constant embeddings and simulated generation. These checks measure data flow and consistency. They do not estimate production relevance. No hosted endpoint received data.

## Release blockers

### Q1 · P0 · Obsolete evidence survives a successful replacement

**Observed.** In hybrid mode, ingest Paris, Rome and Lyon as three distinct single-chunk sources. Query Paris, change the first source to Berlin, then query Paris again with the default top five. The store held three current records. Hybrid search supplied **four** sources, including Paris. Refreshing the sparse index removed it.

[`__init__.py:97–116`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/__init__.py#L97-L116) asks the outer retriever to invalidate. [`retrievers/hybrid.py:49–115`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/retrievers/hybrid.py#L49-L115) owns the BM25 instance but exposes no invalidation method. [`retrievers/sparse/bm25.py:42,179–220`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/retrievers/sparse/bm25.py#L42-L179) accepts unchanged row counts during its five-minute default lifetime, including when the count check raises.

**Release test.** Change content and permissions without changing row count. Require only current, permitted evidence in dense, sparse and fused outputs across warm readers in separate processes. Version the indexes and invalidate every dependent cache on commit.

### Q2 · P0 · Filter semantics diverge between configuration and execution

**Observed.** A configured category with zero matches returned all three travel records. The schema accepts `metadata_filter` ([`core/config/schema.py:240–248`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/config/schema.py#L240-L248)), but the factory forwards only count and threshold to the pipelines ([`_factory.py:151–195`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/_factory.py#L151-L195)). A separate access-control check on a matching category gave these results.

| Search | Category from guard | Same guard plus matching source constraint |
|---|---|---|
| Dense | 3 records | Pipeline error |
| BM25 | 0 records | 0 records |
| Hybrid | 3 records | Pipeline error |
| Expected | 3 records | 1 record |

[`core/guards/apply.py:42–76`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/guards/apply.py#L42-L76) composes a conjunction. [`adapters/vector_dbs/chroma.py:382–388`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/adapters/vector_dbs/chroma.py#L382-L388) wraps the conjunction list as an equality. Pinecone’s local converter does the same ([`adapters/vector_dbs/pinecone.py:488–502`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/adapters/vector_dbs/pinecone.py#L488-L502), remote behavior untested). BM25 compares metadata directly to operator dictionaries ([`retrievers/sparse/bm25.py:162–174`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/retrievers/sparse/bm25.py#L162-L174)).

**Release test.** Enforce a common typed predicate across configured, trusted and user constraints. Require identical eligible IDs for equality, membership, intersections and empty sets in all modes. Reject unsupported predicates before retrieval. Treat authorization separately from optional filters.

### Q3 · P0 · Reranking precedes retrieved-content checks

**Observed.** A recording reranker received original text while the final sources contained only redacted text. Both normal and streaming routes order these operations the same way ([`core/pipeline/query.py:185–196,320–330`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/query.py#L185-L196), [`core/pipeline/async_query.py:244–254,354–364`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/async_query.py#L244-L254)). Cohere forwards candidate text to its client ([`adapters/rerankers/cohere.py:64–72`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/adapters/rerankers/cohere.py#L64-L72)).

**Release test.** Require approval and sanitization before any external processing. Record outbound payloads with fake clients across all four routes. Prove blocked text never leaves the approved boundary. Required policy errors must stop processing. Review the general chain’s default of continuing after errors ([`core/guards/chain.py:45,65–77`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/guards/chain.py#L45-L65)).

## Additional production gaps

**Q4 · P1 · Target selection.** Querying an unconfigured collection created an empty Chroma collection and returned a generated answer. [`core/pipeline/query.py:152–165`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/query.py#L152-L165) selects the request target directly, and [`adapters/vector_dbs/chroma.py:148,341–346`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/adapters/vector_dbs/chroma.py#L148-L341) creates missing collections on read. Require authorized target resolution and embedding compatibility before searching. Test typos and missing targets with zero writes and zero model calls.

**Q5 · P1 · No-evidence behavior.** BM25 returned three zero-score hits for an absent term. With an empty filtered result and the citation guard enabled, a simulated answer still passed. [`guards/groundedness.py:43–59`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/guards/groundedness.py#L43-L59) allows empty sources and otherwise checks word overlap. [`core/pipeline/query.py:593–606`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/query.py#L593-L606) returns candidate provenance, without claim-to-source links. Add distinct insufficient-evidence and retrieval-failure outcomes. Test irrelevant, contradictory, multilingual and missing evidence, including citation accuracy.

**Q6 · P1 · Stream fidelity.** In async iteration over the sync pipeline the producer finished both tokens before the consumer received the first. The opposite bridge also collects the response ([`__init__.py:407–419`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/__init__.py#L407-L419), [`core/pipeline/async_query.py:156–171`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/async_query.py#L156-L171)). Full-output guards intentionally buffer. Streaming ends with metrics lacking usage and sources and skips ordinary evaluation dispatch ([`core/pipeline/query.py:235–243,351–394`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/query.py#L235-L243)). Test first-token timing with a gated producer, bounded buffering, cancellation, guarded release and one terminal event carrying available evidence and usage.

**Q7 · P1 · Scaling and composition.** Static review shows mandatory query embedding even for BM25 ([`core/pipeline/query.py:169–182`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/query.py#L169-L182)). BM25 loads the full corpus under one lock and sorts all scores before filtering ([`retrievers/sparse/bm25.py:157–202`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/retrievers/sparse/bm25.py#L157-L202)). Pinecone restarts enumeration at every offset ([`adapters/vector_dbs/pinecone.py:241–261,460–472`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/adapters/vector_dbs/pinecone.py#L241-L261)). Test lexical retrieval without model calls and measure cold builds, concurrent reads, memory and page counts as the corpus grows.

## Component decisions

Keep the scored-chunk model, row-based fusion, custom retriever interface and reranker adapters as candidates for contract testing. Replace duplicated orchestration with a common retrieval and policy path usable without generation. Separate retrieval scores from reranking scores. Bound context before prompt assembly. Implement or reject unsupported prompt templates ([`core/config/schema.py:255–266`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/config/schema.py#L255-L266), [`_factory.py:721–735`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/_factory.py#L721-L735)). Preserve guarded buffering as an explicit capability and report unsupported stream features honestly.
