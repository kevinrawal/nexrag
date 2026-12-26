"""Evaluate a fixed corpus and prove that regressions fail the same thresholds."""

from nexrag.v1 import NexRAG, RetrievalResult
from nexrag.v1.evaluation import Case, Observation, Thresholds, evaluate


def test_fixed_corpus_passes_and_empty_retrieval_regresses() -> None:
    thresholds = Thresholds(min_recall_at_k=1, min_abstention_accuracy=1, max_total_cost_usd=0)
    with NexRAG() as client:
        paris = client.ingest("Paris train leaves daily")
        oslo = client.ingest("Oslo ferry leaves Monday")
        dataset = (
            Case("rail", "Paris train", frozenset({paris.document_id})),
            Case("ferry", "Oslo ferry", frozenset({oslo.document_id})),
            Case("empty", "Jupiter", frozenset()),
        )
        good = evaluate(
            dataset,
            lambda query, count: Observation(client.retrieve(query, top_k=count), 0),
            top_k=1,
        )
        regression = evaluate(
            dataset,
            lambda query, count: Observation(RetrievalResult((), "fixture"), 0),
            top_k=1,
        )
    assert not thresholds.failures(good)
    assert thresholds.failures(regression) == ("recall_at_k",)
    assert good.invalid_rate == 0 and good.p95_latency_ms >= 0


def test_invalid_result_is_reported_separately() -> None:
    report = evaluate(
        (Case("rail", "Paris", frozenset({"guide"})),),
        lambda query, count: Observation(RetrievalResult((), "fixture"), float("nan")),
        top_k=1,
    )
    assert report.recall_at_k is None
    assert report.invalid_rate == 1
    assert Thresholds(min_recall_at_k=0.8).failures(report) == ("recall_at_k", "invalid_rate")
