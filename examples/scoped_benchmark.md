# Measure scoped retrieval and inspect reranker disclosure

Run `uv run --locked python examples/scoped_benchmark.py` on Python 3.12. The fixture writes 50 passages into each of two tenants. Both tenants use the same query terms. It warms the first tenant's cache, then checks that every result matches that tenant's known document identity.

One x86-64 Linux run with Python 3.12.14 and SQLite 3.53.1 completed 250 warm requests. Recall@1 was 1.000, p50 was 2.927 ms, and p95 was 4.369 ms. Peak traced Python allocations were 68,804 bytes. These timings include tracing overhead and exclude native SQLite allocations. This measures a small warm lexical profile and has no production latency target.

`tests/unit/test_v1_rerank.py` captures the exact data sent to a reranker. Its disclosure hooks redact text, approve the final payload for the selected destination and check current evidence before submission and return. The response keeps local citation metadata. The provider receives sanitized text and ephemeral IDs. The approved provider and current authorization callbacks belong to the host.
