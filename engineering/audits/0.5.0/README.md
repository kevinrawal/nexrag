# NexRAG 0.5.0 production readiness review

[Source snapshot](https://github.com/kevinrawal/nexrag/tree/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802) · [Review ticket](https://github.com/kevinrawal/nexrag/issues/62) · [Product decisions and handover](../../product-direction.md)

**Hold the production release.** A failed replacement can erase the only indexed copy of a source. A successful replacement can still serve an obsolete passage. Fixing one side leaves the other failure intact. The first design decision should be how to commit a document revision and make every reader respect it, including caches, hybrid search and access policy.

This review is a snapshot before redesign. It proposes release conditions. It does not change the SDK or establish a sprint schedule.

[Run the local demonstration](verification.md#local-demonstration-of-ing-01-and-q1) to reproduce both outcomes in one disposable in-memory collection.

## Six release blockers

| ID | Failure and evidence | Required guarantee |
|---|---|---|
| [ING-01](ingestion.md) | A simulated write failure left zero rows for a previously searchable document. | Readers retain the last complete revision until its successor commits. |
| [ING-02](ingestion.md) | Updating only metadata left the original revision. Two identical chunk positions collapsed into one stored row. | Document identity, chunk position and permissions survive a round trip. |
| [Q1](retrieval.md) | After replacing one of three sources, hybrid search returned four sources, including the previous version. | A committed revision is visible consistently across every retrieval path. |
| [Q2](retrieval.md) | A configured filter was dropped. Equivalent constraints also produced conflicting results across retrievers. | Every backend enforces the same eligible document set or rejects the request. |
| [Q3](retrieval.md) | A recording reranker saw original text before a retrieved-content guard redacted it. | Any required content policy runs before sending material to an external processor. |
| [SDK-04](sdk.md) | Static review found that the host must handle session ownership, write scope and policy freshness outside the SDK. | Protected mode binds all state and operations to a trusted scope and honors revocation. |

These are five local reproductions and one missing guarantee for protected deployments. No live customer incident is asserted. P0 blocks production use in the proposed v1 scope. P1 requires a fix or a narrower, documented support claim before shipping that capability. P2 identifies a follow-up improvement.

## How the current engine works

`NexRAG.from_config()` reads YAML, substitutes environment values and validates Pydantic models. `wire()` selects sync or async pipelines sharing a vector store, observer and usually the same embedder. It also assembles a retriever, sampled evaluation runner and query runtime. Direct construction accepts prebuilt pipelines. These are the current boundaries.

```mermaid
flowchart TD
  A[Python facade] --> B[Ingestion]
  B --> C[Load or accept documents]
  C --> D[Sanitize, guard and chunk]
  D --> E[Embed, check model and conflicts]
  E --> F[(Vector store)]
  A --> G[Ordinary query]
  G --> H[Rate limit and optional cache]
  H -->|hit| I[Stored result]
  H -->|miss| J[Input guards and embedding]
  J --> K[Retrieve and optionally rerank]
  F --> K
  K --> L[Retrieved guards and prompt]
  L --> M[LLM and output guards]
  M --> N[Answer, sources and metrics]
  N --> O[Sampled evaluation]
```

Streaming and sessions take separate paths. Sessions fetch history and append turns. Streaming yields text and final metrics on success. Both skip the ordinary query cache. Observers receive stage events. The important differences in policy, evaluation, cancellation and result metadata are covered in the linked reviews.

## Component inventory and engineering judgment

| System | Current implementation | Recommendation |
|---|---|---|
| [Public SDK](sdk.md) | `__init__.py`, `_factory.py`, `core/config/`, `exceptions.py`. YAML, provider dispatch, dotted classes, stage-specific errors. | Keep typed input and contextual errors. Replace the all-at-once factory with capability-specific initialization and one validated Python/YAML model. |
| Interfaces and models | `core/interfaces/` has 17 interface modules. `core/models/` carries documents, chunks, conversations, events, metrics and results. | Preserve typed contracts where tests support them. Separate durable provenance from content reuse and add capability checks, scoped requests and explicit lifecycle ownership. |
| [Ingestion](ingestion.md) | `loaders/`, `chunkers/` and `core/pipeline/`. Text, PDF, automatic or custom loading. Fixed, recursive, sentence, sentence window, token, Markdown, code, semantic and proposition splitting. | Keep direct document input and test each strategy. Replace lossy boundaries, duplicated conflict handling and unbounded scheduling. Add explicit connectors and parser adapters. |
| Embeddings and persistence | `adapters/embedders/` covers OpenAI, Gemini, Hugging Face and Ollama. `adapters/vector_dbs/` covers Chroma and Pinecone. | Test dimensions, model compatibility and revision guarantees per backend. Keep qualified adapters. Remove unsupported claims and unused extras until implementations exist. |
| [Retrieval](retrieval.md) | `retrievers/` includes dense, BM25 and weighted hybrid fusion. `adapters/rerankers/` includes Cohere and cross-encoder. | Keep strategies behind common scope and scoring contracts. Expose independent retrieval and context assembly. Version derived indexes. |
| Policy and state | `guards/` includes access control, PII, prompt injection, grounding, topic and model checks. `core/guards/` applies chains. `caches/`, `core/runtime.py` and `defaults/` provide local cache, sessions, history strategies, rate limits and prompt construction. | Rework mandatory policy enforcement and shared-state interfaces. Retain bounded, optional local implementations for simple workloads. |
| [Generation and operations](operations.md) | `adapters/llms/` covers OpenAI, Anthropic, Gemini, Groq and Ollama. `observers/` and `core/observability/` supply OpenTelemetry, pricing and dispatch. `evaluators/` implements faithfulness, relevance, completeness, coherence and context diversity. | Keep useful provider translations and event models. Replace duplicated retry policy and detached evaluation. Reject invalid scores. Integrate with host tracing. |
| [Delivery](verification.md) | `pyproject.toml`, `uv.lock`, `tests/`, `.github/workflows/`, `docs/` and `vercel.json`. | Retain Python packaging, strict type checks and meaningful tests. Gate on installed artifacts, integration matrices and browser checks. Rebuild the docs experience and add Studio separately. |

## What the tests establish

The expanded suite passed 631 tests with **74.5% statement coverage**. The clean dev-only unit run reported **461 passes and 33 skips**. The built wheel imported successfully. The committed lock failed verification. [Measurement details](verification.md) include the exact test profiles, packaging results, browser viewport checks and BM25 timing and memory observations. [Issue reconciliation](issues.md) maps all 46 existing tickets, including seven open ones.

The evidence comes from executable source, tests, configuration and workflows. Issues were used to compare requested outcomes. Product goals come from the maintainer's decisions. Documentation, comments and docstrings were excluded as evidence of implemented behavior. Local reproductions are supplemental probes outside the checked-in suite. Static findings still require regression fixtures. This review does not certify external providers, distributed isolation, model quality, accessibility or production load.

## Decision for the architecture review

Start with a single acceptance scenario. Ingest one document with repeated text. Read it through dense, sparse, hybrid and cached paths. Change only permissions, interrupt a replacement, restart, complete the replacement and delete the document. Start with two authorized scopes and two readers. Revoke one scope while its cache is warm. Inspect every evidence record, model call and trace. The revoked scope must receive neither evidence nor a generated answer. The authorized scope must see one complete revision throughout replacement. Neither scope may receive deleted evidence after deletion.

That scenario tests the boundary between the host, SDK and storage provider. Use it to decide which backends can make v1 guarantees, which need additional coordination and which belong in experimental support. Review the findings before converting them to architecture decisions, milestones or implementation tickets.
