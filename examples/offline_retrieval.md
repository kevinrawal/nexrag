# Search and edit a document offline

[Ticket #66](https://github.com/kevinrawal/nexrag/issues/66) · [Demo script](offline_retrieval.py) · [Public contract tests](../tests/unit/test_v1_local.py)

This is a development preview in `nexrag.v1`. The top-level `nexrag.NexRAG` import still selects the 0.5 implementation. Use the source branch or a local wheel built from this PR. The released 0.5.0 package does not include the preview.

## Run the demo

From the repository root with Python 3.12 and uv, use a fresh environment. Dependency installation may need a package registry on the first run. The example itself needs no network, credentials or model downloads.

```sh
uv run --no-project --with . python examples/offline_retrieval.py
```

Expected output

```text
Before edit: Paris hosts the cycling festival.
After edit: Berlin hosts the cycling festival.
Search for Paris: insufficient_evidence
Stale delete rejected. Current version preserved.
After deletion: insufficient_evidence
```

## Use the asynchronous client

```python
import asyncio
from nexrag.v1 import AsyncNexRAG


async def main() -> None:
    async with AsyncNexRAG() as rag:
        await rag.ingest("Bicycles travel free on weekends.", source="rail-guide")
        result = await rag.retrieve("bicycles")
        for hit in result.evidence:
            print(hit.source, hit.text, hit.score)


asyncio.run(main())
```

One engine owns one ephemeral index. Closing discards its contents. Reuse a client across requests. The sync client starts one worker thread on its first indexed operation and serializes callers. Use the async client on one host event loop. Both support context managers and explicit close. After a fork, construct a new client.

## What to expect

- Pass literal text. Paths and URLs stay literal. The optional source is a display label. Repeated labels and identical inputs produce separate documents. Each document is one passage at position zero.
- Search uses Unicode word tokens after case folding. The score is the fraction of distinct query terms present. Only positive matches appear. Insertion order breaks ties. Search scans the collection. Punctuation-only input yields no evidence. This version performs no stemming, semantic matching, normalization of combining characters or language-specific segmentation.
- Each successful operation gets a trace ID. Evidence is a snapshot. Later edits do not change results already returned. Use the active revision from a successful write to condition edits or deletion. A stale revision raises `RevisionConflictError`. A missing document raises `DocumentNotFoundError`. An invalid replacement leaves the prior version available.
- The public profile accepts up to 1,000 documents, 65,536 code points per document and 1,048,576 text code points total. Source labels are limited to 1,024, queries to 4,096 and identifiers to 128. The default top five can be changed to 1–100. These limits bound input sizes. They do not guarantee memory usage or response time.
- Use only public test data. There is no durable recovery, tenant policy, cross-worker state, model generation or telemetry export yet. Calling `query()` raises `CapabilityError`. A local result is evidence for the caller to use directly.

## Review evidence

The expanded suite passed 653 tests on CPython 3.12.14 with provider extras, local Chroma and cached tokenizer data. The 22 new cases in a focused run covered 263 of 271 statements under `src/nexrag/v1`. These figures apply to this development snapshot. The local wheel installed with only its base dependencies in a fresh environment. Independent review identified fairness and validation issues. A cooperative checkpoint now precedes each asynchronous admission and lengths are checked before whitespace scans. No live provider qualification is implied.
