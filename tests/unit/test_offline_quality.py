from pathlib import Path
from typing import Any

import pytest
from engineering.qualification.offline_quality import load_fixture, run

FIXTURE = Path(__file__).resolve().parents[2] / "examples" / "quality_corpus.json"


@pytest.fixture(scope="module")
def quality_report() -> dict[str, Any]:
    return run(load_fixture(FIXTURE), top_k=5)


def test_offline_strategies_report_revisions_and_abstention(quality_report: dict[str, Any]) -> None:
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


def test_citation_support_and_judge_failures_are_separate(quality_report: dict[str, Any]) -> None:
    citations = quality_report["citations"]
    assert citations["supported_fraction"] == 0.4
    assert citations["evaluated"] == 5
    assert citations["invalid"] == 2
    assert citations["judge_exceptions"] == 1
    assert citations["invalid_judge_returns"] == 1
    zero_overlap = next(row for row in citations["rows"] if row["id"] == "unsupported-no-overlap")
    assert zero_overlap["cited_evidence_count"] == 2
    assert zero_overlap["supported_fraction"] == 0


def test_indexed_scores_and_held_out_policy(quality_report: dict[str, Any]) -> None:
    strategies = quality_report["retrieval"]
    lexical = strategies["indexed-lexical"]
    assert lexical["recall_at_k"] == lexical["abstention_accuracy"] == 1
    assert not lexical["failures"]
    dense = strategies["indexed-dense"]
    filtered = strategies["indexed-dense-policy"]
    assert dense["invalid_rate"] == lexical["invalid_rate"] == filtered["invalid_rate"] == 0
    # The final three places for engineering-work come from seven zero-score ties.
    engineering = next(row for row in dense["rows"] if row["case_id"] == "engineering-work")
    assert [hit["score"] for hit in engineering["hits"][2:]] == [0.0] * 3
    assert dense["recall_at_k"] == (14 + engineering["recall"]) / 16
    assert dense["abstention_accuracy"] == 0
    assert dense["failures"] == ("abstention_accuracy",)
    raw = {row["case_id"]: row["hits"] for row in dense["rows"]}
    assert len(raw) == 18
    assert raw["unknown-planet"][0]["score"] == pytest.approx(0.18156825)
    assert raw["unknown-medical"][0]["score"] == pytest.approx(0.0727393)
    assert "payments@r2" in {hit["label"] for hit in raw["payment-current"]}
    assert not {"payments@r1", "nightbus@r1"} & {
        hit["label"] for hits in raw.values() for hit in hits
    }
    policy = quality_report["dense_policy"]
    assert policy["cutoff"] == max(policy["calibration_scores"].values())
    assert policy["cutoff"] == pytest.approx(0.24913642)
    for row in filtered["rows"]:
        hits = raw[row["case_id"]]
        assert row["hits"] == (hits if hits[0]["score"] > policy["cutoff"] else [])
    assert filtered["abstention_accuracy"] == 1
    assert filtered["recall_at_k"] == 0.625
    assert filtered["failures"] == ("recall_at_k",)
    assert filtered["false_abstentions"] == [
        "bike-alias",
        "failed-signals",
        "dogs",
        "reserved-seat",
        "payment-current",
        "engineering-work",
    ]
    for diagnostic in quality_report["transit_no_answer_diagnostic"].values():
        assert len(diagnostic["rows"]) == 4
        assert diagnostic["abstention_accuracy"] == diagnostic["invalid_rate"] == 0
        assert "failures" not in diagnostic


def test_legacy_fixture_skips_index(monkeypatch: pytest.MonkeyPatch) -> None:
    data = load_fixture(FIXTURE)
    data.pop("dense_calibration")
    data.pop("transit_no_answer")
    data["cases"] = [data["cases"][0], data["cases"][-1]]
    monkeypatch.setattr("engineering.qualification.offline_quality.NexRAG.build_index", None)
    result = run(data, top_k=5)
    assert set(result["retrieval"]) == {"bm25", "exact-lexical", "exact-hybrid"}
    assert result["dense_policy"] is None
    assert result["citations"]["evaluated"] == 5


@pytest.mark.parametrize("calibration", [[], None])
def test_explicit_calibration_must_be_nonempty(calibration: object) -> None:
    data = load_fixture(FIXTURE)
    data["dense_calibration"] = calibration
    with pytest.raises(ValueError, match="nonempty"):
        run(data, top_k=5)


def test_calibration_rejects_query_overlap() -> None:
    data = load_fixture(FIXTURE)
    data["dense_calibration"][0]["query"] = data["cases"][-1]["query"].upper() + "?"
    with pytest.raises(ValueError, match="separate"):
        run(data, top_k=5)


def test_invalid_dense_query_is_never_an_abstention() -> None:
    data = load_fixture(FIXTURE)
    data["cases"] = [{"id": "no-vector", "query": "!!!", "relevant_ids": []}]
    data.pop("transit_no_answer")
    reports = run(data, top_k=5)["retrieval"]
    for name in ("indexed-dense", "indexed-dense-policy"):
        assert reports[name]["invalid_rate"] == 1
        assert reports[name]["rows"][0]["hits"] is None
        assert reports[name]["abstention_accuracy"] is None
        assert "invalid_rate" in reports[name]["failures"]
