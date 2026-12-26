# NexRAG

NexRAG is an embeddable retrieval-augmented generation engine for Python 3.12 and later. It provides document ingestion, retrieval and cited generation with sync and async clients. Applications can use the engine offline, supply their own providers, or use the stages independently.

This branch prepares an internal v1 release candidate. See the qualification record for verified profiles and pending release checks.

## Quickstart

```python
from nexrag import NexRAG

with NexRAG() as engine:
    engine.ingest("The Paris train leaves daily.", source="timetable")
    for hit in engine.retrieve("Paris").evidence:
        print(hit.text, hit.source)
```

The default engine keeps text in memory. Pass a local SQLite filename to retain committed revisions and receipts across restarts. For an application that already runs an event loop, use `AsyncNexRAG` with an async context manager.

## Integrate

- Create a local configuration with `nexrag-v1 init`. Run `nexrag-v1 doctor` to inspect the available capabilities.
- Route text, Markdown, PDF and host parsers through the [structured ingestion API](examples/structured_ingestion.md).
- Use [SQLite revision and recovery semantics](examples/durable_retrieval.md), or evaluate the [PostgreSQL profile](examples/postgres.md).
- Bind a [host scope and policy](examples/access_policy.md) when operating on protected collections.
- Compare [lexical, dense and hybrid retrieval](examples/hybrid_retrieval.md). Use an injected provider for [cited generation](examples/generation.md).
- Review [v1 qualification and release procedures](engineering/releases/v1.md) and the [release roadmap](ROADMAP.md).

## Migrate from 0.5

The package now exports the redesigned engine at `nexrag.NexRAG` and `nexrag.AsyncNexRAG`. The `nexrag.v1` import path continues to work. Calls using 0.5 pipeline configuration can retain their existing 0.5 version or explicitly import the migration facade from `nexrag.legacy`.

The v1 catalog is a different persistence format. Reingest the original source material into a new catalog. Run a smoke query before switching application traffic. Back up old data and retain the old environment until the new deployment is verified.

## Support and license

Use [GitHub issues](https://github.com/kevinrawal/nexrag/issues) for ordinary support. Follow [the security reporting process](SECURITY.md) for vulnerability reports.

Licensed under [Apache 2.0](LICENSE).
