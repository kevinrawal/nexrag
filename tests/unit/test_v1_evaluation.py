"""Evaluate a fixed corpus and prove that regressions fail the same thresholds."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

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


@pytest.mark.parametrize(
    ("candidate_top_k", "flags", "expected_exit"),
    [(2, ("--explain",), 0), (1, (), 1)],
)
def test_cli_gates_candidate_against_versioned_fixture(
    candidate_top_k: int, flags: tuple[str, ...], expected_exit: int
) -> None:
    fixture = Path(__file__).resolve().parents[2] / "examples" / "evaluation_fixture.json"
    baseline_top_k = 3 - candidate_top_k
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "nexrag.v1.eval_cli",
            str(fixture),
            "--baseline-top-k",
            str(baseline_top_k),
            "--candidate-top-k",
            str(candidate_top_k),
            *flags,
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == expected_exit, result.stderr
    report = json.loads(result.stdout)
    baseline, candidate = report["baseline"], report["candidate"]
    assert candidate["abstention_accuracy"] == 1
    assert candidate["invalid_rate"] == 0
    assert candidate["total_cost_usd"] == 0
    assert candidate["p95_latency_ms"] >= 0
    if candidate_top_k == 2:
        assert baseline["recall_at_k"] == pytest.approx(5 / 6)
        assert baseline["failures"] == ["recall_at_k"]
        assert candidate["recall_at_k"] == 1 and candidate["failures"] == []
        baseline_cases = {row["case_id"]: row for row in baseline["rows"]}
        candidate_cases = {row["case_id"]: row for row in candidate["rows"]}
        assert baseline_cases["rail-and-ferry"]["recall"] == 0.5
        assert candidate_cases["rail-and-ferry"]["recall"] == 1
        assert candidate_cases["unknown"]["correct_abstention"] is True
    else:
        assert baseline["recall_at_k"] == 1 and baseline["failures"] == []
        assert candidate["recall_at_k"] == pytest.approx(5 / 6)
        assert candidate["failures"] == ["recall_at_k"]
        assert "rows" not in baseline and "rows" not in candidate
