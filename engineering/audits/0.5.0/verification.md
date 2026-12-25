# Verification and release engineering

All checks used [ace73e1](https://github.com/kevinrawal/nexrag/tree/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802) on Linux, CPython 3.12.14 and uv 0.13.9. Results are a single environment snapshot. The local probes used synthetic data. Release decisions need a declared support matrix and repeatable workload measurements.

## REL-01 · P1 · Green CI leaves important paths untested

| Check | Result |
|---|---|
| Clean archive, dev extra and unit directory, matching CI selection | 461 passed, 33 skips reported |
| Ruff and strict mypy, dev environment | Passed, 106 source files checked by mypy |
| Expanded dependencies, unit and integration directories | 631 passed, zero skipped in 47.23 s with coverage |
| Statements covered by the expanded suite | 4,439 of 5,957 (74.5%) |
| `src/nexrag/core` only | 1,669 of 2,071 (80.6%) |
| Configuration factory | 156 of 380 (41.1%) |
| Observer package | 126 of 355 (35.5%) |
| Evaluator package | 105 of 189 (55.6%) |

A skip can represent an entire module during collection. CI misses coverage in Chroma, ingestion conflicts, guards, search, provider adapters, token chunking and telemetry. The integration directory contains 15 tests using in-memory Chroma with synthetic embeddings and a simulated generator in the query suite. They validate plumbing. They do not measure answer quality or certify live providers. Even 100% coverage of the memory cache package left the stale-write case in [SDK-03](sdk.md) undetected.

The expanded run used pytest 9.0.3, pytest-cov 7.1.0, Pydantic 2.13.4, Chroma 1.5.9, rank-bm25 0.2.2, OpenAI 2.38.0, Groq 1.7.0, google-genai 2.10.0, tiktoken 0.13.0 and OpenTelemetry SDK 1.42.1. The tokenizer needed a cached `cl100k_base` file. The default download returned HTTP 403 here. An offline copy matched the digest pinned in tiktoken. No test code changed.

**Repeat in disposable checkouts.** Run `uv lock --check` separately on a fresh checkout and expect it to fail on this revision. Use the original revision for each run. The non-locked sync commands can rewrite the checkout's lockfile. The expanded run resolved dependencies in a scratch copy and loaded the original `src` directly.

```sh
uv sync --extra dev
uv run ruff check src/ tests/
uv run mypy src/nexrag
uv run pytest -o addopts= -q -rs tests/unit
```

```sh
uv sync --extra dev --extra chromadb --extra openai --extra gemini \
  --extra groq --extra tiktoken --no-install-project
ANONYMIZED_TELEMETRY=False PYTHONPATH=src .venv/bin/python -m pytest \
  -p no:cacheprovider -o addopts= --tb=short -q -rs --cov=nexrag \
  --cov-report=term --cov-report=json tests/unit tests/integration
```

**Gate.** Require a minimal-install job and an expanded integration job that fails on unexpected skips. Run contract checks for every official adapter, plus offline, concurrency, cancellation, recovery, authorization, credential redaction and browser tests. Pin test assets. Track coverage by package and branch. The agreed core target is at least 90%, alongside explicit behavioral gates. Version evaluation datasets and compare recall, answer support, cost and latency against a reviewed baseline.

## REL-02 · P1 · Distribution and publishing checks

- `uv lock --check` failed. The source declares Groq in [`pyproject.toml:57–59`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/pyproject.toml#L57-L59), but the committed lock lacks the extra. Selecting it with frozen sync failed. Re-resolving in a disposable workspace enabled the expanded suite.
- `uv build` produced an sdist and wheel. The wheel installed into a clean virtual environment with base dependencies and imported as `0.5.0`. The wheel contained `py.typed`. Neither archive included the repository's LICENSE file. Include the license text in both and verify distribution metadata and third-party notices before release.
- [`.github/workflows/ci.yml:19–47`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/.github/workflows/ci.yml#L19-L47) tests only Python 3.12, although the package accepts Python 3.12 and newer. Type checks allow missing imports for several optional dependencies. [`.github/workflows/publish.yml:41–67`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/.github/workflows/publish.yml#L41-L67) checks an input version against a source import, runs unit tests and builds. The workflow has no installed-wheel test, tag-to-revision gate or explicit dependency on a passed integration matrix. External environment approval settings were not verified.

**Gate.** Require a clean locked install, compatibility jobs on declared versions, dependency and license checks, and a published artifact manifest. Verify the exact sdist and wheel in isolated environments including examples and optional extras. Use validated release inputs, least-privilege publishing and a maintainer approval tied to the tested artifacts. Rehearse rollback and yanking. No release workflow was triggered.

## PERF-01 · P1 · Lexical search cost grows with corpus size

BM25 measurement using a preallocated list of chunks, an in-memory slicing store, no network and no embedding cost. Each row contained `item {i} product series {i%30} country {i%17} class {i%5}`. Retrieve `product 42` with top five. Cold is the median first call across three new retrievers. Warm is the median of 15 calls on the last instance. An independent cold call used `tracemalloc` after allocating the input rows. Memory excludes input rows, untracked native allocations and database costs.

| Rows | Cold median | Warm median | Additional retained Python memory | Peak |
|---:|---:|---:|---:|---:|
| 1,000 | 4.0 ms | 0.35 ms | 0.64 MiB | 0.82 MiB |
| 10,000 | 43.1 ms | 4.69 ms | 6.47 MiB | 8.09 MiB |
| 50,000 | 253.7 ms | 26.68 ms | 32.85 MiB | 43.04 MiB |

The cache avoids rebuilding on a warm read. Each read still scores and sorts a complete collection. The local index dictionary has no capacity bound. Freshness checks and rebuilds share one lock. With disk caching enabled, [`retrievers/sparse/bm25.py:246–284`](https://github.com/kevinrawal/nexrag/blob/ace73e1a84dd8f38182e7c2f9ddd3a0ebca01802/src/nexrag/retrievers/sparse/bm25.py#L246-L284) uses a collection-based path and deserializes local Python objects. Limit this to trusted private storage pending a portable, versioned format with store and revision identity.

**Gate.** Keep a small embedded option with explicit resource bounds. Evaluate indexed lexical providers with the same relevance set. Measure mixed reads and updates across collection sizes and worker counts. Report p50/p95/p99, memory, throughput, cancellation, retries, cost and recall. The numbers here are microbenchmarks, not a traffic forecast or an SLA.

## WEB-01 · P1 · Web and developer onboarding

The site deploys five standalone HTML pages and shared CSS from `docs/` via `vercel.json`. Inline handlers provide theme controls, tabs, copy and navigation. No live retrieval service, generated API verification, installable Studio, packaged CLI or browser job appears in the tracked build.

A Playwright check served the pages over local HTTP and used headless Chromium with external assets blocked. At 390 × 850, `document.documentElement.scrollWidth` measured 1,139 px for `docs.html`, 890 for `architecture.html` and 473 for `story.html`. The other two measured 390. At 1,440 × 850 all five measured 1,440. This check measures page overflow only. It does not certify accessibility or reproduce the hosted site.

**Gate.** Test narrow and wide screens with and without external resources, keyboard navigation, focus, contrast, search, links and a complete example. Keep code and wide diagrams locally scrollable. Publish versioned API content from the SDK, validate exported configurations and isolate the public sample playground from private Studio sessions. Verify Studio installation, safe local defaults, storage selection, retrieval evidence and trace inspection using a synthetic project.

## Local demonstration of ING-01 and Q1

Run this in a fresh process from the repository root at the audited revision using the expanded environment above. Set `PYTHONPATH=src` and `ANONYMIZED_TELEMETRY=False`. It uses a new memory collection, the original factory, constant embeddings and a simulated generator. No provider accounts are needed. The private storage attribute is used only to observe counts and inject the failure.

Expected for v1 is three current sources after replacing Paris with Berlin and three intact rows after a subsequent failed edit. At the audited revision this printed three stored rows, four evidence entries (Berlin, Lyon, Paris and Rome) and two remaining rows after the failed edit. The fixed vectors make this an identity and freshness check only.

```python
from unittest.mock import MagicMock, patch
from uuid import uuid4

from nexrag import NexRAG
from nexrag._factory import wire
from nexrag.core.config.schema import NexRAGConfig
from nexrag.exceptions import PipelineError

collection = f"demo_{uuid4().hex}"
config = NexRAGConfig.model_validate({
    "ingestion": {
        "embedder": {"provider": "ollama", "model": "fixture"},
        "vector_db": {
            "default_collection": collection,
            "collections": {collection: {"mode": "memory"}},
        },
    },
    "query": {
        "retriever": {"provider": "hybrid"},
        "llm": {"provider": "ollama", "model": "fixture"},
    },
    "observability": {"enabled": False},
})
embedder = MagicMock(model_name="fixture", dimensions=4)
embedder.embed.side_effect = lambda texts: [[0.5] * 4 for text in texts]
embedder.embed_query.return_value = [0.5] * 4
model = MagicMock(model_name="fixture")
model.generate.return_value = ("fixture", None)
with (
    patch("nexrag._factory._build_embedder", return_value=embedder),
    patch("nexrag._factory._build_llm", return_value=model),
):
    engine = NexRAG(*wire(config))


def index_city(key, city):
    text = f"{city} is the destination for this year's international cycling festival."
    engine.ingest(text, metadata={"source": key})


for key, city in zip("abc", ["Paris", "Rome", "Lyon"], strict=True):
    index_city(key, city)
engine.query("Paris")
index_city("a", "Berlin")
store = engine._ingestion._vector_db
print("Current rows", store.count(collection))
print("Hybrid evidence", sorted(s.content.split()[0] for s in engine.query("Paris").sources))
with patch.object(store, "upsert", side_effect=RuntimeError("simulated write failure")):
    try:
        index_city("a", "Oslo")
    except PipelineError:
        print("Rows after failed replacement", store.count(collection))
```
