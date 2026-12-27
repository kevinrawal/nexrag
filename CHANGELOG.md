# Changelog

All notable changes to NexRAG will be documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.1.0]

### Added

- Opt-in passage-vector reuse for exact dense and hybrid searches in managed public SQLite catalogs. Warm searches can reuse unchanged passage vectors across process restarts. Exact ranking still scans up to 1,000 selected passages, and latency depends on encoding cost and SQLite overhead. See the [offline example](examples/sqlite_vector_reuse.md) and [qualification report](engineering/qualification/vector-reuse.md).

## [1.0.0]

### Added

- Sync and async engines for offline retrieval, durable SQLite revisions, structured ingestion and protected collections.
- Exact lexical, dense and hybrid retrieval, explicit reranker disclosure, cited generation, runtime controls and evaluation.
- Qualified local PostgreSQL, Qdrant and Redis profiles, versioned documentation and loopback Studio.
- Installed-wheel checks across Linux, macOS and Windows, dependency audits and release artifact digests.

### Changed

- The redesigned clients now live at the top-level `nexrag` import. The `nexrag.v1` import path continues to work and the 0.5 facade is available under `nexrag.legacy`.
- Migrate by reingesting source documents into a new catalog. See the [migration instructions](README.md#migrate-from-05).
- ChromaDB and Pinecone install extras are outside the v1 install extras.

### Legacy maintenance carried forward

### Fixed

- **Hybrid retrieval no longer drops identical text from different documents.** `HybridRetriever` fused the dense and sparse result sets keyed by `content_hash` (a hash of the chunk text only), so two chunks with identical text originating from **different** documents — stored as separate rows under distinct `row_id`s — collided and one was silently discarded. Fusion now keys by `row_id` (the same document-scoped key the vector DB stores under), so distinct documents are preserved while the same stored chunk appearing in both the dense and sparse lists is still merged.

### Changed

- **ChromaDB queries no longer fetch unused embedding vectors.** `ChromaDBAdapter.query()` requested `include=[..., "embeddings"]` but never read them; every query serialized and returned `top_k × dimension` floats that were immediately discarded. The adapter now requests only `documents`, `metadatas`, and `distances`, cutting per-query bandwidth and memory. Results are unchanged.

---

## Legacy changes since 0.5.0

### Added

- **Async query-cache methods (`BaseQueryCache.aget` / `aset`).** New async variants with default implementations that run the sync methods in a thread pool, so existing sync-only cache backends keep working unchanged. The facade's `async_query` now calls `aget`/`aset` instead of the sync methods directly — a network-backed cache (e.g. Redis) no longer blocks the event loop on every cache read/write. (Foundation for #57; the raw-query interface change that makes semantic caching implementable is deferred to a follow-up.)

### Fixed

- **Custom cache backends receive top-level cache config.** `query.cache.similarity_threshold`, `max_size`, and `ttl_seconds` are now forwarded to a `backend: custom` cache's constructor (previously only `params` was passed, so these had to be duplicated manually). Forwarding is signature-aware — a field is only passed when the custom class declares it (or a `**kwargs`), and explicit `params` always win — so a backend that doesn't accept those names is never broken.
- **Pluggable rate-limiter backend (`query.rate_limit.backend`).** New `BaseRateLimiter` interface; the built-in `TokenBucketRateLimiter` now implements it, and `query.rate_limit.backend: custom` + `class` resolves a user-supplied limiter (e.g. a Redis-backed one for multi-process correctness) — the same `backend` + `class` convention already used by `query.cache` and `query.session`. Default (`backend: memory`) behaviour is unchanged. (Foundation for #56; per-user / `scope` limiting to follow.)
- **Rate-limit config now validates at load time.** `RateLimitConfig` gained validators matching `CacheConfig`/`SessionConfig`: `requests_per_minute <= 0` and `burst <= 0` now fail with a clear `ConfigError` at config-load instead of surfacing later (or, for `burst`, being silently clamped to `1`). `backend: custom` requires `class`. `TokenBucketRateLimiter` now also raises `ValueError` on `burst <= 0`, consistent with `requests_per_minute`.

---

## [0.5.0] - 2026-06-26

Stateful query layer — a pluggable query-result cache, multi-turn sessions with context
strategies, a client-side rate limiter, and truly batched embedding for `ingest_batch()`.

### Added

- **Query-result cache (`query.cache`).** New `BaseQueryCache` interface + default `InMemoryQueryCache` (exact-match, LRU + TTL, per-collection version invalidation). The facade checks the cache before `query()` / `async_query()` and invalidates a collection's entries after any ingest into it. Config: `enabled`, `backend` (`memory` | `custom`), `strategy` (`exact` | `semantic`), `max_size`, `ttl_seconds`, `class`. Semantic strategy requires a custom backend (the built-in cache is exact-only, by design); streaming responses are not cached.
- **Multi-turn sessions (`query.session`).** New `BaseSessionStore` interface + default `InMemorySessionStore` (TTL, `persist: false` privacy mode). New facade methods `query_session()`, `async_query_session()`, `clear_session()`, and `delete_turns(session_id, before=...)`. Retrieval always uses only the current query; conversation history is injected into the prompt.
- **Context-management strategy (`query.session.context_strategy`).** New `BaseContextStrategy` interface + `WindowStrategy` (last N turns) and `TokenBudgetStrategy` (fit a token budget) defaults. Config: `type` (`window` | `token_budget` | `custom`), `max_history_turns`, `max_tokens`, `class`.
- **Client-side rate limiter (`query.rate_limit`).** New `TokenBucketRateLimiter` applied at the facade before every query entry point. Config: `enabled`, `requests_per_minute`, `burst`. `LLMRateLimitError` gained a `retry_after_seconds` attribute (`None` for provider-originated 429s).
- **`async_ingest_batch()`** facade method.

### Changed

- **`ingest_batch()` now truly batches embeddings.** Every chunk across the whole batch is embedded in a single `embed()` call (one provider round-trip instead of one per source); the fingerprint is checked once, while idempotency and writes stay per source. Return type is unchanged (`list[IngestionResult]`); results now share the batch `pipeline_id` and report the batch latency.
- **Startup warning for streaming + output guards.** When an output guard chain is enabled, `from_config()` logs a warning that `stream_query()` / `astream_query()` buffer the full response (output guards cannot edit an already-sent stream). Behaviour is unchanged — the warning makes the trade-off explicit.
- **(Breaking) `BasePromptBuilder.build()` gained an optional `history` parameter** (`build(query, chunks, history=None)`); `DefaultPromptBuilder` renders a "Conversation so far" block when history is present. Custom prompt builders must accept `history=None`.

---

## [0.4.0] - 2026-06-15

Breadth and security — Gemini and Pinecone providers, a production chunking suite, a
pluggable guardrails layer, and full OpenTelemetry observability.

### Added

- **Gemini provider.** `GeminiLLM` (`llm.provider: gemini`) and `GeminiEmbedder` (`embedder.provider: gemini`) via the unified `google-genai` SDK. Install `nexrag[gemini]`. Default models `gemini-2.5-flash` / `gemini-embedding-001`.
- **Pinecone vector store.** `PineconeVectorDB` (`vector_db.provider: pinecone`) — each NexRAG collection maps to a Pinecone namespace in one serverless index, created lazily on first upsert. Install `nexrag[pinecone]`.
- **Production chunking suite.** New strategies: `token` (tiktoken), `sentence`, `sentence_window`, `markdown` (header path), `code` (tree-sitter), `semantic`, `proposition`; `fixed` is now wired. New extras `nexrag[tiktoken]`, `nexrag[code]`. `ChunkerConfig` gains nested `embedder` / `llm` sub-configs resolved **independently** of the pipeline's main models — `semantic` requires `chunker.embedder`, `proposition` requires `chunker.llm`.
- **Guardrails security layer.** A `BaseGuard` (verdict `ALLOW` · `BLOCK` · `REDACT`) composed into `ingestion` / `input` / `retrieved` / `output` chains under a top-level `guardrails:` block, each with a `policy: fail_open | fail_closed`. Shipped guards: `pii` (`nexrag[pii]`), `access_control`, `prompt_injection`, `groundedness`, `topic`, `model`. See [SECURITY.md](SECURITY.md). Facade query methods gain an optional `auth_context` param; new `GuardrailError` / `GuardrailBlockedError` exported from the top-level package.
- **OpenTelemetry observability.** Full metrics, traces, and logs. Prometheus pull (`/metrics` scrape endpoint) and OTLP push (gRPC/HTTP to any OTel Collector or Grafana Alloy). Always-on metrics cover every pipeline stage: latency, token counts, retrieval scores, cost, embedding, and ingestion stats. Install `nexrag[observability]`. Configure under `observability.exporters`.
- **LLM-as-judge evaluators.** Faithfulness, answer relevance, completeness, coherence, and context diversity — run off the response path (sampled, fire-and-forget). Each evaluator takes an independent `llm` / `embedder` sub-config; results emitted as the `nexrag.eval.metric_value` OTel histogram. Opt-in under `observability.evaluations`. New public module `nexrag.evaluators`; the `NexRAG` facade gains an `evaluation_runner` attribute.

---

## [0.3.3] - 2026-06-12

Hardening pass from an external code review — idempotency correctness, observability
coverage, and a leaner dependency footprint.

### Fixed

- **Per-source idempotency.** `on_conflict` (`skip` / `overwrite`) decisions are now made independently per `metadata["source"]` instead of across the whole batch. A brand-new document is no longer dropped just because it shares an `ingest_documents()` / `ingest_batch()` call with an already-ingested one (`skip`), and an unchanged document is no longer deleted-and-rewritten just because another document in the same call changed (`overwrite`).
- **Idempotency lookup failures are isolated.** A `VectorDBError` while looking up one source no longer wipes the deduplication state collected for the other sources; the affected source is written and a `failed` event is emitted for it.
- **Cross-document chunk-ID collisions.** Vector-DB row IDs are now derived from `sha256(parent_doc_id:content_hash)` (`Chunk.row_id`) instead of the bare `content_hash`. Two documents containing identical text (shared boilerplate, disclaimers) now keep separate rows with correct `parent_doc_id`/`source`, and overwriting one document can no longer delete another's chunk.
- **Streaming no longer hides in-flight errors.** `stream_query()` / `astream_query()` no longer `yield` the final `RunMetrics` from a `finally` block. An LLM error mid-stream now propagates promptly to the consumer (instead of being suspended behind a metrics object), and abandoning the iterator early no longer risks `generator ignored GeneratorExit`. `RunMetrics` is yielded only on success; failure-path metrics travel via the `failed` event.
- **Embedder fingerprint check** does a best-effort compare-and-set (re-read after write) so a racing first-ingest with a different embedder raises `EmbedderMismatchError` instead of silently producing a mixed-model collection.

### Added

- **`failed` pipeline events on every stage.** Previously only the streaming LLM stage emitted `status="failed"`. Now every stage runner (loader, sanitizer, chunker, embedder, fingerprint, idempotency, retriever, reranker, prompt builder, LLM, index writer) emits exactly one `failed` event with `error_type` + `message` before raising, plus a pipeline-level `failed` event — observers see a terminal event for every run, in both sync and async pipelines.
- **`BM25Retriever` disk-persisted index.** The built index is cached to disk under `.nexrag/bm25` (L2) in addition to memory (L1), so a cold process — or the first query after an L1 invalidation — reloads the prebuilt index instead of re-tokenising the full corpus. On-disk entries are trusted only while the collection's document count is unchanged and the TTL has not expired. Corpus fetch is paginated (`get_all` now accepts `limit`/`offset`) to avoid a single unbounded read.

### Changed

- **Packaging (breaking).** `chromadb` and `openai` are no longer core dependencies — `pip install nexrag` now installs only `pydantic` + `pyyaml`. Install the default stack with `pip install "nexrag[openai,chromadb]"`. Dependency version floors now live solely in the extras (single source of truth).
- **`BM25Retriever` `cache_ttl` now defaults to `300` seconds** (was `None`/no expiry) so multi-worker deployments don't serve indefinitely-stale keyword results by default. Note: cache invalidation remains single-process; see the retriever docstring.

---

## [0.3.1] - 2026-06-10

### Added

- `stream_query()` and `astream_query()` now yield `RunMetrics` as the final stream item — callers access per-stage latencies (`embedder`, `retriever`, `reranker`, `prompt_builder`, `llm`) and `chunks_retrieved` without a separate non-streaming call; use `isinstance(item, RunMetrics)` to separate tokens from the metrics object
- `RunMetrics` exported from the top-level `nexrag` package (`from nexrag import NexRAG, RunMetrics`)
- BM25 index caching — corpus is built once per collection on first query and reused across subsequent queries; TTL configurable via `cache_ttl` on `BM25Retriever`; cache invalidated automatically after every `ingest()`, `ingest_documents()`, and `async_ingest()` call
- `BM25Retriever.invalidate_cache(collection=None)` — public API to flush cache for one collection or all
- Per-collection ChromaDB isolation — when collections declare different `(mode, path, host, port)` configs, each collection is routed to its own `ChromaDBAdapter` instance (backed by `_MultiChromaAdapter`); collections sharing the same config share one adapter instance
- `pyproject.toml` extras: `all-sparse` (`bm25`), `all-rerankers` (`cohere` + `cross-encoder`), `all-retrieval` (`all-sparse` + `all-rerankers`) for targeted installs without pulling PyTorch

### Fixed

- `stream_query()` and `astream_query()` return types corrected from `Iterator[str]` / `AsyncIterator[str]` to `Iterator[str | RunMetrics]` / `AsyncIterator[str | RunMetrics]`
- All pre-LLM pipeline stages (embed, retrieve, rerank, prompt_build) now timed in the streaming path, matching the non-streaming `query()` / `async_query()` behaviour

---

## [0.3.0] - 2026-05-31

### Added

**Async support**
- Async ABCs on all pipeline interfaces (`async_embed`, `async_generate`, `async_retrieve`, `async_upsert`, etc.) with `asyncio.to_thread` defaults
- `AsyncIngestionPipeline` and `AsyncQueryPipeline` — opt in via `mode: async` in config
- `NexRAG.async_query()`, `NexRAG.async_ingest()` facade methods

**Streaming**
- `QueryPipeline.stream()` — sync token-by-token LLM streaming
- `NexRAG.stream_query()` (sync) and `NexRAG.astream_query()` (async) on the public facade

**Hybrid & sparse retrieval**
- `BM25Retriever` — corpus-level keyword retrieval
- `HybridRetriever` — fused dense+sparse with configurable `alpha` weight
- `BaseSparseRetriever` interface; pluggable sparse retriever system with `SparseConfig`
- `provider: bm25` and `provider: hybrid` options in `RetrieverConfig`
- `BaseVectorDB.get_all()` / `async_get_all()` — required by BM25 corpus fetch

**Reranking**
- Optional post-retrieval reranking stage in both sync and async query pipelines
- `BaseReranker` ABC; `CohereReranker` and `CrossEncoderReranker` adapters
- `reranker:` block in `QueryConfig` (`provider`, `model`, `api_key`, `top_n`)

**Observability**
- Token usage (`prompt_tokens`, `completion_tokens`, `total_tokens`) in LLM `completed` events and `PipelineResult.token_usage`
- `RunMetrics` frozen dataclass — per-run latency breakdown by stage; attached to `PipelineResult.metrics` and `IngestionResult.metrics`
- `ConsoleObserver` prints per-stage latency summary and token count

**Multi-collection routing**
- `ingest()`, `ingest_batch()`, `ingest_documents()`, `async_ingest()` accept `collection: str | None`
- `IngestionResult.collection_used` field

**PDF metadata extraction**
- `PDFLoader` extracts up to 8 standard metadata fields (`author`, `title`, `subject`, `creator`, `producer`, `created_at`, `modified_at`, `page_count`)
- `LoaderConfig` gains `include_metadata` and `metadata_fields` fields

**Config**
- `VectorDBConfig` gains `upsert_batch_size`, `query_batch_size`, `max_retries`, `retry_delay`
- `NexRAGConfig` gains `mode: sync | async`
- `per-call metadata` param on all `ingest*()` methods

### Changed

- Loaders are now converter-only: `PDFLoader.load()` accepts `bytes`; `RawTextLoader.load()` accepts `str`. Passing a file path raises `LoaderError`.
- `AutoLoader` redesigned from file-extension dispatch to content-type dispatch
- `IngestionPipeline.ingest()` uses `doc.with_metadata()` (non-mutating) instead of `doc.metadata.update()`
- `ChunkerConfig.strategy` reduced from 5 literals to `recursive | custom` (unimplemented values removed)
- `bm25_top_k` config key renamed to `sparse_top_k`
- `StageName` gains `"reranker"` and `"pipeline"` entries

### Fixed

- `ChromaDBAdapter`: six bugs fixed — `None` metadata crash, missing struct fields (`chunk_index`, `total_chunks`, `parent_doc_id`) on round-trip, filter operator always `$eq`, missing batch upsert, connection retry, unimplemented `list_collections()`
- `Document.doc_id` stabilised across re-ingests via `sha256(source)[:32]` when `metadata["source"]` is set
- `AutoLoader` no longer injects `source="raw_text"` fallback on text documents
- `loader source` metadata made optional — absent source skips idempotency check
- `QueryPipeline.stream()` pre-LLM stages wrapped in outer `try/except`

---

## [0.2.0] - 2026-05-28

First public release. Full naive RAG pipeline — ingest a document, query it, get a structured result.

### Added

**Core pipeline**
- `IngestionPipeline`: hash-based idempotent ingestion (Loader → Sanitizer → Chunker → Embedder → VectorDB)
- `QueryPipeline`: embed → retrieve → prompt → LLM with structured `PipelineResult`
- `NexRAG` facade: `from_config()`, `ingest()`, `ingest_batch()`, `query()`
- `_factory.py`: SRP wiring module — builds and connects all components from config

**Config system**
- Pydantic v2 schema (`NexRAGConfig`) mapping 1:1 to `nexrag.yaml`
- YAML loader with `${ENV_VAR}` substitution — secrets never hardcoded
- Dynamic dotted class path resolver with secret-key redaction in error messages
- `nexrag.example.yaml` — copy-paste starting template

**Interfaces (ABCs)**
- `BaseLoader`, `BaseSanitizer`, `BaseChunker`, `BaseEmbedder`, `BaseVectorDB`
- `BaseRetriever`, `BasePromptBuilder`, `BaseLLM`, `BaseObserver`
- All 9 stages are swappable via `class:` in YAML

**Data models**
- `Document`, `Chunk` (with SHA-256 `content_hash`), `ScoredChunk`
- `PipelineResult`, `PipelineEvent`, typed exception hierarchy (`NexRAGError` subclasses)

**Loaders**
- `PDFLoader` — text extraction via `pypdf`
- `RawTextLoader` — plain `.txt` / `.md` files
- `AutoLoader` — auto-detects loader by file extension (`.pdf`, `.txt`, `.md`)

**Chunkers**
- `RecursiveChunker` — paragraph-aware splitting with configurable `chunk_size`, `chunk_overlap`, `min_chunk_size`

**Embedders**
- `OpenAIEmbedder` — batched embeddings via OpenAI API, configurable `batch_size` and `max_retries` with exponential backoff
- `OllamaEmbedder` — local embeddings via Ollama; one call per text (no batch endpoint)
- `HuggingFaceEmbedder` — batched embeddings via HuggingFace Inference API (`InferenceClient.feature_extraction`); supports Dedicated Endpoints via `base_url`

**LLMs**
- `OpenAILLM` — chat completions with streaming support and configurable `max_retries`
- `OllamaLLM` — local inference via Ollama with streaming
- `AnthropicLLM` — Claude models via Anthropic Messages API; handles `system=` separately; retry/backoff on rate limits

**Vector databases**
- `ChromaDBAdapter` — three modes: `memory` (ephemeral), `persistent` (disk), `server` (remote `HttpClient`)

**Retrievers**
- `DenseRetriever` — cosine similarity search with `top_k` and `score_threshold` filtering

**Prompt builder**
- `DefaultPromptBuilder` — numbered context blocks, configurable system prompt and context format

**Observability**
- `ConsoleObserver` — structured JSON or text event logging at configurable log level
- `NoOpObserver` — zero-overhead no-op for when observability is disabled

**Retry / resilience**
- Exponential backoff with jitter on `OpenAIEmbedder`, `OpenAILLM`, `AnthropicLLM`
- `max_retries` configurable per component in YAML (default 2; set 0 to disable)

**Tests**
- 213 unit tests — 100% pass, mypy strict clean, ruff clean
- All adapter tests use `sys.modules` injection — no optional packages required in CI

### Changed
- `LLMConfig`: removed dead `streaming: bool` field (never read by `QueryPipeline`)

---

## Version History

| Version | Date | Description |
|---|---|---|
| 0.3.1 | 2026-06-10 | Streaming metrics, BM25 caching, per-collection ChromaDB isolation, targeted extras |
| 0.3.0 | 2026-05-31 | Async pipelines, streaming, hybrid/sparse retrieval, reranking, RunMetrics, multi-collection routing |
| 0.2.0 | 2026-05-28 | Public release — full naive RAG pipeline |
