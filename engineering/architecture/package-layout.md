# Package layout and client generations

This page maps the import and execution boundaries of the v1 SDK and the legacy pipeline. See the [indexed SQLite boundary proposal](indexed-package-boundary.md) for the planned first package move.

## Public paths

| Import | Client | Intended use |
| --- | --- | --- |
| `from nexrag import NexRAG, AsyncNexRAG` | v1 local SDK | Stable short import paths retained for 1.0 applications. |
| `from nexrag.v1 import NexRAG, AsyncNexRAG` | Same v1 classes | Explicit generation path; it is object-identical to the root export. |
| `from nexrag.legacy import NexRAG` | 0.5 pipeline facade | Migration path for configured ingestion/query pipelines. This is a distinct class. |

The root `nexrag` package imports `nexrag.v1` and re-exports its clients and value/error types. Both public v1 paths therefore resolve to the same objects. `NexRAGError` is defined once in `nexrag.exceptions`; v1 contract errors derive from it, so callers can catch a shared base error across the generations. The two generations otherwise have different contracts and their similarly named client classes are not interchangeable.

## Execution flows

### v1 local SDK

`nexrag` → `nexrag.v1` → `_clients.py` → `_local.py` (lexical retrieval and in-memory operation) or `_catalog.py` (SQLite persistence). The client composes `sources.py`, `contracts.py`, `access.py`, `generation.py`, `hybrid.py`, and `runtime.py` as needed. The packaged command entry points are all v1 paths: `nexrag` and `nexrag-v1` call `v1.cli:main`, `nexrag-studio` calls `v1.studio:main`, and `nexrag-eval` calls `v1.eval_cli:main`.

The root and v1 imports load the v1 SDK module graph, but do not load `legacy`, `_factory`, or `core` pipeline modules. Provider SDKs and provider adapters are also not imported by these public imports. Provider integrations remain optional and should be loaded only by the code path that uses them.

### Legacy configured pipeline

`nexrag.legacy` → `_factory.wire()` + `core.config.loader` → `core.config.schema` and `core.config.resolver` → adapter / loader / retriever / guard builders → sync or async `core.pipeline` components → the legacy `NexRAG` facade. `legacy.NexRAG.from_config()` loads YAML and assembles the configured stages; the legacy facade also accepts prebuilt ingestion and query pipelines. The factory is an internal assembly boundary, not a public import path. The exception hierarchy in `nexrag.exceptions` is shared by both flows.

Legacy integrations can require optional extras selected by the YAML configuration (for example `openai`, `pdf`, `bm25`, or `observability`). Importing the legacy facade itself does not select a provider or call an external service. Tests that exercise a configured provider-backed pipeline must install the matching extra and use offline fakes or fixtures unless a separate live qualification explicitly authorizes network access.

## Where retrieval work belongs

The v1 retrieval implementation currently lives in `nexrag.v1`. New work should preserve the root aliases and the offline, local client contract. Retrieval for the configured pipeline generation belongs in `nexrag.retrievers`, its `core.interfaces` contract, and `_factory.py` wiring. Keep provider-specific behavior behind optional adapters. If a feature should work in both generations, define and test the boundary deliberately instead of importing the legacy factory into the v1 public import graph.

## Migration risks

Moving or renaming `nexrag.NexRAG`, `nexrag.AsyncNexRAG`, or the exported v1 values/errors can break existing 1.0 imports even if `nexrag.v1` remains available. Moving `legacy.NexRAG`, the old retriever interfaces, or factory configuration modules can break migration users and custom dotted `class_path` values. Moving a console target can break installed entry points. Add aliases and a deprecation window before any such move; do not infer that a module is safe to move merely because its name begins with `_`.

## Reproducible surface check

From a clean checkout with Python 3.12 and the project test dependencies:

```sh
python -m pytest tests/unit/test_sdk_surface.py
```

The first subprocess blocks imports of known provider packages while importing both public v1 paths, checks object identity and shared error classes, and confirms the legacy/factory/core graph was not imported. The second subprocess checks that explicit legacy import remains available and distinct. For an installed-artifact check, build and install a wheel outside the checkout:

```sh
uv build --wheel --out-dir /tmp/nexrag-wheel
python -m venv /tmp/nexrag-wheel-env
/tmp/nexrag-wheel-env/bin/pip install /tmp/nexrag-wheel/nexrag-1.0.0-py3-none-any.whl
cd /tmp
/tmp/nexrag-wheel-env/bin/python -c 'import nexrag, nexrag.v1; assert nexrag.NexRAG is nexrag.v1.NexRAG; print(nexrag.__version__)'
```

This check verifies the built artifact and import surface without provider extras or network calls. It does not exercise a real external provider or a live configured pipeline.
