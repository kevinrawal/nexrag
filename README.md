# NexRAG

```text
███╗   ██╗███████╗██╗  ██╗██████╗  █████╗  ██████╗
████╗  ██║██╔════╝╚██╗██╔╝██╔══██╗██╔══██╗██╔════╝
██╔██╗ ██║█████╗   ╚███╔╝ ██████╔╝███████║██║  ███╗
██║╚██╗██║██╔══╝   ██╔██╗ ██╔══██╗██╔══██║██║   ██║
██║ ╚████║███████╗██╔╝ ██╗██║  ██║██║  ██║╚██████╔╝
╚═╝  ╚═══╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝

●plug ⇄swap ▶scale
```

[![PyPI version](https://img.shields.io/pypi/v/nexrag.svg)](https://pypi.org/project/nexrag/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

**Embed retrieval in your Python app. Keep control of the data and the models.**

NexRAG is a Python SDK for retrieval-augmented generation (RAG). Give your search UI or agent a way to look up passages and see which source and revision each one came from. Return those passages directly, or supply a generator to produce a cited answer.

[Website](https://nexrag-docs.vercel.app/) · [Developer guide](https://nexrag-docs.vercel.app/v1.html) · [Examples](examples/) · [Releases](https://github.com/kevinrawal/nexrag/releases)

## Quickstart

Run your first search locally with Python 3.12 or later. No API key, model download or database server is required.

```bash
pip install nexrag==1.0.0
```

```python
from nexrag import NexRAG

with NexRAG() as engine:
    engine.ingest("The Paris train leaves daily.", source="timetable")
    for hit in engine.retrieve("Paris").evidence:
        print(f"[{hit.source}] {hit.text}")
```

The example prints `[timetable] The Paris train leaves daily.`. To try your own text in a browser, run `nexrag-studio` and open the local URL it prints.

## Architecture overview

![NexRAG runs inside your application. Ingestion writes to a local catalog. Retrieval returns evidence directly or feeds an optional generator for a cited answer.](docs/architecture.svg)

`NexRAG` and `AsyncNexRAG` share the same engine. Use the async client in an application that already runs an event loop.

- **Start in memory.** `retrieve()` uses lexical search. `answer()` uses that same search and passes a bounded selection of evidence to your generator.
- **Keep revisions across restarts.** Open `NexRAG(database="catalog.db")` and give each write a unique `operation_key`. Reuse the same key when retrying that write. SQLite also supports structured files, exact hybrid search and protected collections.
- **Connect public collections.** The [PostgreSQL catalog](examples/postgres.md) and [read-only Qdrant search](examples/external.md) are separate interfaces for public data. Use the SQLite policy binding for protected data.

## Integrate

- Create a local configuration with `nexrag-v1 init`. Run `nexrag-v1 doctor` to inspect the available capabilities.
- Route text, Markdown, PDF and host parsers through the [structured ingestion API](examples/structured_ingestion.md).
- [Recover interrupted SQLite writes](examples/durable_retrieval.md) and inspect receipts.
- Preview the upcoming 1.1.0 feature for [reusing passage vectors in a public SQLite catalog](examples/sqlite_vector_reuse.md).
- Bind a [host scope and policy](examples/access_policy.md) when operating on protected collections.
- Compare [lexical, dense and hybrid retrieval](examples/hybrid_retrieval.md). Use an injected provider for [cited generation](examples/generation.md).
- Set [runtime limits and quotas](examples/runtime_controls.md) and [evaluate retrieval quality](examples/evaluation.md).
- Review [v1 qualification and release procedures](engineering/releases/v1.md) and the [release roadmap](ROADMAP.md).

## Migrate from 0.5

The package now exports the redesigned engine at `nexrag.NexRAG` and `nexrag.AsyncNexRAG`. The `nexrag.v1` import path continues to work. Calls using 0.5 pipeline configuration can retain their existing 0.5 version or explicitly import the migration facade from `nexrag.legacy`.

The v1 catalog is a different persistence format. Reingest the original source material into a new catalog. Run a smoke query before switching application traffic. Back up old data and retain the old environment until the new deployment is verified.

## Support and license

Use [GitHub issues](https://github.com/kevinrawal/nexrag/issues) for ordinary support. Follow [the security reporting process](SECURITY.md) for vulnerability reports.

Licensed under [Apache 2.0](LICENSE).
