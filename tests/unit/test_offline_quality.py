from pathlib import Path

import pytest
from engineering.qualification.offline_quality import load_fixture, run


@pytest.fixture(scope="module")
def quality_report() -> dict:
    fixture = Path(__file__).resolve().parents[2] / "examples" / "quality_corpus.json"
    return run(load_fixture(fixture), top_k=5)


def test_offline_strategies_report_revisions_and_abstention(quality_report: dict) -> None:
    reports = quality_report["retrieval"]
    assert reports["bm25"]["recall_at_k"] == 1
    assert reports["bm25"]["abstention_accuracy"] == 1
    assert reports["exact-lexical"]["recall_at_k"] == 1
    assert reports["exact-lexical"]["abstention_accuracy"] == 1
    assert reports["exact-hybrid"]["recall_at_k"] == 1
    assert reports["exact-hybrid"]["abstention_accuracy"] == 0
    assert quality_report["thresholds"]["min_recall_at_k"] == 0.8
    assert quality_report["thresholds"]["min_abstention_accuracy"] == 1.0
    current = next(row for row in reports["bm25"]["rows"] if row["case_id"] == "nightbus-current")
    assert current["recall"] == 1
    assert quality_report["cost"] == {
        "known": True,
        "total_usd": 0.0,
        "note": "offline CPU/local catalog; no provider calls",
    }


def test_citation_support_and_judge_failures_are_separate(quality_report: dict) -> None:
    citations = quality_report["citations"]
    assert citations["supported_fraction"] == 0.4
    assert citations["evaluated"] == 5
    assert citations["invalid"] == 2
    assert citations["judge_exceptions"] == 1
    assert citations["invalid_judge_returns"] == 1
    zero_overlap = next(row for row in citations["rows"] if row["id"] == "unsupported-no-overlap")
    assert zero_overlap["cited_evidence_count"] == 2
    assert zero_overlap["supported_fraction"] == 0
