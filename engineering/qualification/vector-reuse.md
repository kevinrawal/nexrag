# SQLite vector reuse qualification

**Go for opt-in public SQLite passage vector reuse.** The offline checks preserved exact ranking, denied disclosure, and the existing capacity limit. Warm searches eliminated passage encoding calls. The measured SQLite overhead makes an overall latency improvement workload-dependent.

## Correctness and isolation

The candidate wheel was built from `be89c55`, which includes the public boundary and benchmark changes together with vector integration at `c980610`. The published and candidate distributions both identify as NexRAG 1.0.0. Each qualification phase printed its installed module path to distinguish the two wheels.

- Five independent tests passed with the candidate wheel installed outside the checkout. Sync and async clients agreed with reuse enabled and disabled. Comparisons include ordered evidence, revisions, positions, branch ranks, underfill and scores within a relative tolerance of `1e-13` and an absolute tolerance of `1e-15`.
- The tests exercised source and document filters, an empty selection, two separate catalogs, idempotent replay, an edit from another client during encoding, an encoder interruption, a subsequent replacement and deletion, and a revision change. The stale and interrupted calls left zero published rows. The successful replacement re-encoded one passage and the query. The deleted passage disappeared while an unchanged passage stayed reusable.
- Storage methods were instrumented to fail on access during protected, custom disclosure and lexical searches. Protected and custom disclosure searches encoded only the redacted input. A grant revoked during the disclosure callback and an explicit embedding denial both prevented encoder calls. Captured logs, stdout, stderr and denial messages contained no test secret.
- A corrupt requested vector raised `VectorStoreError` before any encoder call. Purge recovered cold search in that catalog. An incompatible table raised the same error on the opted-in path, preserved its existing row and allowed the default path to return its normal result.
- The published PyPI 1.0.0 wheel seeded the catalog and later opened, searched and updated it after the candidate populated the vector table. The next candidate process encoded the revised passage and the query. Another candidate process encoded only the query, showing durable reuse after a process restart. The prior revision's vector row was retired.

## Cold and warm measurements

The comparison uses the baseline's synthetic timetable fixture, counting encoder (two binary64 dimensions), reference ranks and measurement helpers. Every case starts from its own copy of the same newly seeded catalog, so document and revision identities are shared across modes and one case cannot prewarm another. The warm series starts on a newly opened client. The OS page cache was left in place. The first request includes vector table creation and publication but excludes client construction. Times include tracing overhead, and Python allocation peaks exclude native SQLite allocations.

All 27 cases agreed exactly with the baseline reference and each other. Both modes raised `CapacityError` for 1,001 passages before any encoding for all three strategies. The full 1,000-passage dense and hybrid cases each made 1,001 encoder calls on the cold request. On ten warm requests, each fell from 10,000 passage and ten query calls to zero passage and ten query calls. The filtered 1,000-passage fixtures selected 333 passages and skipped 3,330 warm passage calls. Lexical and empty selections made zero encoder calls in either mode.

One Linux x86-64 run with Python 3.12.14, SQLite 3.53.1, seed 105 and ten warm samples per case produced the following measurements for unfiltered searches. Each cell gives disabled → enabled. Times are milliseconds. The memory columns give peak traced bytes.

| Passages | Strategy | Cold | Warm p50 | Warm p95 | Cold memory | Warm memory | SQLite bytes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | Dense | 6.00 → 22.66 | 3.06 → 5.00 | 6.19 → 7.31 | 36,540 → 42,883 | 35,668 → 40,271 | 61,440 → 69,632 |
| 10 | Hybrid | 5.53 → 32.38 | 5.58 → 5.63 | 11.75 → 11.43 | 36,430 → 41,733 | 36,878 → 39,625 | 61,440 → 69,632 |
| 100 | Dense | 13.35 → 30.29 | 8.60 → 18.33 | 11.54 → 22.10 | 94,987 → 119,990 | 94,739 → 122,933 | 102,400 → 155,648 |
| 100 | Hybrid | 12.55 → 30.32 | 11.15 → 20.05 | 21.00 → 23.62 | 103,663 → 126,521 | 103,319 → 136,641 | 102,400 → 155,648 |
| 1,000 | Dense | 62.57 → 159.16 | 59.28 → 161.95 | 83.12 → 233.48 | 719,602 → 878,144 | 664,298 → 982,264 | 679,936 → 1,142,784 |
| 1,000 | Hybrid | 85.49 → 272.44 | 127.19 → 184.99 | 173.75 → 257.24 | 831,288 → 1,045,982 | 940,296 → 1,149,566 | 679,936 → 1,142,784 |

At 1,000 passages, vector storage added 462,848 bytes in both dense and hybrid cases. Lexical requests left catalog size equal across modes. The fixtures use a cheap offline encoder, so SQLite work dominated and warm latency increased for the large dense and hybrid cases. The call counts measure avoided encoding directly. Actual inference cost, wall-clock savings and disk growth depend on the encoder, dimensions and workload. No provider or paid API was used.

## Reproduce outside the checkout

Run from the integrated repository. All fixture paths below are temporary.

```sh
uv sync --locked --extra dev
uv run --locked --extra dev ruff check src/ tests/ examples/qualify_vector_*.py
uv run --locked --extra dev mypy src/nexrag
uv run --locked --extra dev pytest tests/unit/ -rs -q

work="$(mktemp -d)"
uv build --wheel --out-dir "$work"
uv venv --python 3.12 "$work/candidate"
uv venv --python 3.12 "$work/published"
uv pip install --python "$work/candidate/bin/python" "$work"/nexrag-*.whl pytest
uv pip install --python "$work/published/bin/python" nexrag==1.0.0
cp examples/benchmark_exact.py examples/qualify_vector_*.py "$work/"
cp tests/unit/test_v1_vector_qualification.py "$work/"
cd "$work"
./candidate/bin/python -m pytest -q test_v1_vector_qualification.py
./candidate/bin/python qualify_vector_reuse.py > benchmark.json

./published/bin/python qualify_vector_rollback.py rollback.sqlite seed
./candidate/bin/python qualify_vector_rollback.py rollback.sqlite original-cold
./candidate/bin/python qualify_vector_rollback.py rollback.sqlite original-warm
./published/bin/python qualify_vector_rollback.py rollback.sqlite old-write
./candidate/bin/python qualify_vector_rollback.py rollback.sqlite edited-cold
./candidate/bin/python qualify_vector_rollback.py rollback.sqlite edited-warm
```

Ruff and mypy passed. The CI-equivalent unit suite passed 714 tests with 49 skips for optional dependencies, including ChromaDB, Gemini, Groq, OpenAI, tiktoken, OpenTelemetry, Qdrant, HTTPX, pypdf and Marko. The separate candidate-wheel acceptance run passed all five tests. Coverage was offline and did not include live services or provider extras.
