# Ingestion and index integrity

At `ace73e1`, loading produces a list of text documents. The pipeline stabilizes identifiers, sanitizes and guards each document, splits it, embeds the chunks, checks collection metadata and conflicts, then writes vectors. The facade invalidates caches after success. Both execution modes implement these steps separately.

**Evidence.** Paths below are relative to `src/nexrag/`. Local checks used synthetic text, in-memory Chroma, deterministic four-dimensional embeddings and simulated failures. No live model or Pinecone endpoint was tested. Findings explicitly labeled static follow from the implementation.

## ING-01 · P0 · Replacement can remove the last good revision

**Reproduced.** After indexing one source, a simulated upsert failure on revised content left zero rows. Overwrite deletes prior rows before writing the replacement. A lookup error can also turn a conflict check into an insert. The async lock covers one pipeline instance only.

[`core/pipeline/ingestion.py:630–670,695–720`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/ingestion.py#L630-L670) and [`core/pipeline/async_ingestion.py:99,623–659,685–697`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/async_ingestion.py#L99-L623).

**Release check.** Stage each revision and publish it only after verification. Interrupt every phase, restart and race two writers using separate clients. Readers must see one complete revision. An unknown prior state must stop replacement. Verify recovery and cleanup on each supported backend.

## ING-02 · P0 · Document identity loses metadata and repeated passages

**Reproduced.** Ingesting unchanged text with revision metadata changed from 1 to 2 triggered another embedding call, wrote zero chunks and left revision 1. Two identical eight-character windows produced two reported writes but only one persisted row. The stored chunk still reported a total of two.

**Static.** A source label replaces the caller's document ID. Row identity uses the parent and chunk text. Comparing sets of row IDs loses order, multiplicity and metadata changes, including permission updates. A display name alone cannot reliably distinguish documents in shared storage.

[`core/pipeline/ingestion.py:332–355,610–669,815–835`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/ingestion.py#L332-L355), [`core/models/chunk.py:40–51`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/models/chunk.py#L40-L51), [`adapters/vector_dbs/chroma.py:95–103`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/adapters/vector_dbs/chroma.py#L95-L103) and [`adapters/vector_dbs/pinecone.py:101–108`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/adapters/vector_dbs/pinecone.py#L101-L108).

**Release check.** Separate scoped document identity, revision, chunk position and reusable embedding identity. Round-trip duplicate passages, reordered sections, repeated filenames and permission changes. Preserve exact provenance and refresh permissions without embedding identical content again.

## ING-03 · P1 · Partial batches can leave stale results

**Reproduced.** Failing the second source left the first in Chroma. The facade raised and never called the retriever's invalidation hook. Both batch implementations also record latency before the write loop.

[`__init__.py:228–233,690–698`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/__init__.py#L228-L233), [`core/pipeline/ingestion.py:278–306`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/ingestion.py#L278-L306) and [`core/pipeline/async_ingestion.py:277–305`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/async_ingestion.py#L277-L305).

**Release check.** Return explicit per-source outcomes, include storage time, invalidate all committed changes across workers and resume only incomplete work. Verify with prewarmed query and sparse caches.

## ING-04 · P1 · A write can report success without storing data

**Reproduced.** The validated Chroma configuration accepted a negative upsert batch size. The write loop performed no work. The result reported one write against an empty collection.

[`core/config/schema.py:167–179`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/config/schema.py#L167-L179), [`adapters/vector_dbs/chroma.py:124–132`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/adapters/vector_dbs/chroma.py#L124-L132) and [`core/pipeline/ingestion.py:698–720`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/ingestion.py#L698-L720).

**Release check.** Enforce positive batch sizes in both configuration and direct constructors. Reject invalid values before mutation. Distinguish attempted, skipped, acknowledged and failed writes.

## ING-05 · P1 · Chunk boundaries can lose text or exceed limits

**Reproduced.** A 512-character paragraph followed by a blank line and “Key exception.” lost the exception with recursive defaults. With size 8 and overlap 3, “foo abcdefgh” yielded a 12-character chunk. Markdown retained a 30-character paragraph with size 8. One-token windows split an emoji into replacement characters using `cl100k_base`.

[`chunkers/recursive.py:76–78,160–180`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/chunkers/recursive.py#L76-L78), [`chunkers/markdown.py:87–104`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/chunkers/markdown.py#L87-L104), [`chunkers/token.py:56–68`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/chunkers/token.py#L56-L68) and [`chunkers/_util.py:49–66`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/chunkers/_util.py#L49-L66).

**Release check.** Define units and enforce input budgets before embedding. Merge or explicitly report short fragments. Check Unicode fidelity, paragraph boundaries, overlap, oversized blocks and source offsets across all nine built-in strategies. Track generated propositions separately from original evidence.

## ING-06 · P1 · Batch size does not cap concurrency

**Reproduced.** A yielding synthetic async embedder saw 100 simultaneous calls for 100 chunks with batch size one. Both pipelines retain the complete batch. Ollama creates a semaphore per call, so it cannot impose a shared provider limit.

[`core/pipeline/ingestion.py:261–284`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/ingestion.py#L261-L284), [`core/pipeline/async_ingestion.py:261–284,483–505`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/core/pipeline/async_ingestion.py#L261-L284) and [`adapters/embedders/ollama.py:95–124`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/adapters/embedders/ollama.py#L95-L124).

**Release check.** Bound in-flight work per provider, stream batches and test cancellation, retries and peak memory under load. Validate vector count, dimensions and finite values per batch before mutation.

## ING-07 · P1 · Backend contracts need explicit guarantees

**Static.** Pinecone's metadata lookup uses a single ranked query capped at 10,000 matches. A larger source can leave stale rows. Fingerprint reads conflate failed fetches with absent metadata. Chroma similarly treats malformed fingerprint JSON as absent.

[`adapters/vector_dbs/pinecone.py:46,212–239,286–299`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/adapters/vector_dbs/pinecone.py#L46-L212) and [`adapters/vector_dbs/chroma.py:261–273`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/adapters/vector_dbs/chroma.py#L261-L273).

**Release check.** Require exhaustive revision membership or a durable manifest, separate missing and unavailable states, and test large replacements and unreadable metadata before promoting an adapter.

## Component decisions

| Area | Recommendation |
|---|---|
| Loaders | Retain raw text, PDF and custom loader entry points. Separate acquisition from parsing. Auto mode treats strings as content and recognizes PDF bytes. The PDF parser joins pages and lacks OCR. Preserve page and block references and test scanned and mixed PDFs. See [`loaders/auto.py:52–72`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/loaders/auto.py#L52-L72), [`loaders/pdf.py:142–162`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/loaders/pdf.py#L142-L162), [`_factory.py:518–549`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/_factory.py#L518-L549). |
| Chunking and embedding | Retain replaceable strategies and provider adapters behind shared input, output and retry contracts. Check provider settings end to end. The factory omits the configured retry count for Hugging Face at [`_factory.py:377–385`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/_factory.py#L377-L385). |
| Storage and orchestration | Replace duplicated conflict logic with a single revision lifecycle covering create, update, delete, replay and recovery. Keep backend-specific transport behind contract tests. Retain direct document ingestion for callers with existing parsers. |
