# Offline retrieval and citation quality

## Predeclared indexed experiment (#143)

Keep the existing 18 evaluation queries and fixture gates fixed at k=5.
Require recall >= 0.8, no-answer accuracy 1.0, invalid rate <= 0.05,
provider spend <= $0 and separate citation support >= 0.4. Report all
answerable queries left empty (false abstentions) as recall losses.
For a host-only policy, take the maximum top-1 indexed dense score on the
four separate no-answer queries in `dense_calibration`. Keep the entire
top-k list only if its best score strictly exceeds that cutoff. Fail
calibration if any example lacks a valid scored result. This is the lowest
strict cutoff rejecting all observed negatives. Do not tune on evaluation.

`examples/quality_corpus.json` is a small redistributable mixed workload: 18
queries over 18 logical transit documents (20 revisions), including aliases,
overlapping evidence, two deliberately unanswerable questions, and two documents
replaced with newer revisions. `relevant_ids` use stable `logical-id@revision`
labels. The runner ingests the first revision and applies later revisions through
`NexRAG.update`, then maps SDK evidence back to those fixture labels.

Run the report from the repository root:

```sh
uv run python engineering/qualification/offline_quality.py
```

The command exits 1 when any strategy misses a configured gate. With this
fixture, `exact-hybrid` intentionally exits as a gate failure because it returns
neighbors for both no-answer cases; BM25 and exact lexical pass.

Use `--top-k 1` or `--fixture PATH` to repeat at another cutoff or with a
compatible fixture. JSON includes per-case and aggregate recall, correct
abstention, invalid retrieval rate, measured p95, cost, and threshold failures.
The compared paths are local FTS5 BM25 (`retrieve`), the SDK exact lexical
strategy, and exact hybrid ranking using the included `quality-hash-v1` encoder.
That encoder has 128 signed hashed unigram/bigram dimensions, uses Python regex
tokenization `[a-z0-9]+`, and is a deterministic API-path probe rather than a
semantic model. It does not stand in for a production embedding model or its
tokenizer.

At `top_k=5`, the observed run returned BM25 recall 1.0, abstention 1.0, invalid
rate 0; exact lexical recall 1.0, abstention 1.0, invalid rate 0; exact hybrid
recall 1.0, abstention 0, invalid rate 0. The dense branch returns nearest
neighbors for the deliberately unanswerable queries, so hybrid fails the
abstention threshold. All strategies cost $0.00 because the run is local and
makes no provider calls. Citation support was 0.4 over five usable judgments:
two claims were supported and three cited-but-unsupported claims were rejected,
including one zero-overlap claim citing two passages. Two additional judge cases
were reported invalid separately (one raised, one returned a non-boolean).
Thresholds are fixture regression targets; the known judge-failure demonstrations
intentionally remain in the report.

The printed p95 is diagnostic only. It depends on the host, Python, filesystem,
warmup and contention, and is not gated by this fixture. Latency must be measured
on a warmed representative deployment before setting a production budget. The
fixture does not qualify remote providers, model-specific token budgets, semantic
entailment, access-control filtering, or a published/indexed retrieval path.
Provider cost is unknown here because no provider call is made. The indexed
benchmark and publication behavior remain separate qualification work.

This fixture contract is independent of storage identifiers and can be reused by
an indexed harness: preserve the `logical-id@revision` labels and compare each
backend's returned evidence to the same `relevant_ids`. Do not use runtime
latencies from this small fixture to rank backends.
