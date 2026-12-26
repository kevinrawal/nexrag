# Compare retrieval against a labeled corpus

Use `nexrag.v1.evaluation` to record document recall, no-answer accuracy, p95 latency, known cost and invalid samples. Maintain stable case IDs and label document identities for the exact version of your corpus. Use the same corpus, query order, result limit and thresholds across candidates.

The [version 1 timetable fixture](evaluation_fixture.json) contains two single-document cases, one case that needs both documents, and one unanswerable case. It pins full document recall, correct abstention, zero cost and zero invalid samples. Compare two result limits with the local lexical engine after installing NexRAG.

```sh
nexrag-eval examples/evaluation_fixture.json --baseline-top-k 1 --candidate-top-k 2 --explain
```

The baseline has recall of 5/6 because it returns only one of the two documents for `rail-and-ferry`. The candidate has full recall and the command exits with status 0. `--explain` includes per-case metrics, so you can see which case accounts for the difference. Set the candidate limit back to one to reproduce the regression. The command reports `recall_at_k` as a candidate failure and exits with status 1.

```sh
nexrag-eval examples/evaluation_fixture.json --baseline-top-k 2 --candidate-top-k 1
```

The unit suite runs both comparisons against the checked-in fixture. It also exercises an empty retriever and invalid observations at the Python API boundary.

```sh
uv run --locked --extra dev pytest tests/unit/test_v1_evaluation.py
```

Invalid observations count toward a separate invalid rate. If a required quality or cost measure has no usable data, its threshold fails. Latency includes failed observations. Measure a warmed representative workload before setting a production latency budget. For citation support, see the [host-supplied judge](../src/nexrag/v1/citation_eval.py).
