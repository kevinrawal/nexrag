# Compare retrieval against a labeled corpus

Use `nexrag.v1.evaluation` to record document recall, no-answer accuracy, p95 latency, known cost and invalid samples. Maintain stable case IDs and label document identities for the exact version of your corpus. Use the same corpus, query order, result limit and thresholds across candidates.

The fixed regression fixture in `tests/unit/test_v1_evaluation.py` checks two answerable queries and one unanswerable query. It sets the quality and cost limits before comparing a working lexical engine and a deliberately empty retriever.

```sh
uv run --locked --extra dev pytest tests/unit/test_v1_evaluation.py
```

Invalid observations count toward a separate invalid rate. If a required quality or cost measure has no usable data, its threshold fails. Latency includes failed observations. Warm the actual workload separately before collecting a production latency budget. Citation support and provider judges require separate evidence and are outside this fixture.
