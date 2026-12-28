from dataclasses import replace
from unittest.mock import Mock

import pytest
from engineering.qualification.evidence_support import (
    Claim,
    Probe,
    observe,
    run,
    summarize,
    supports,
)
from engineering.qualification.offline_quality import HashEncoder

from nexrag.v1 import IndexUnavailable, NexRAG


def test_ruling_needs_one_complete_notice() -> None:
    claim = Claim("Garden ferry fare", "2026-06-04", 5, "USD")
    assert supports(claim, ["Garden ferry fare on 2026-06-04 is 5 USD."])
    assert not supports(
        claim,
        [
            "Garden ferry fare on 2026-06-04 is 5 EUR.",
            "Garden ferry fare on 2026-06-04 is 5.",
            "Garden ferry fare on 04/06/2026 is 5 USD.",
            "Garden ferry fare on 2026-06-05 is 5 USD.",
            "Garden ferry fare on 2026-06-04 is 6 USD.",
            "Garden bus fare on 2026-06-04 is 5 USD.",
        ],
    )
    with pytest.raises(ValueError):
        supports(replace(claim, day="2026-02-31"), [])


def test_failures_are_distinct_from_abstentions() -> None:
    row = dict(expected="x", hits=[], raw_ns=1, check_ns=1, checked=None)
    result = summarize([row, dict(row, hits=None), dict(row, checked=False)], "checked")
    assert (
        result["invalid_retrieval"] == result["invalid_judge"] == result["false_abstentions"] == 1
    )
    assert not result["passed"]


def test_frozen_experiment() -> None:
    pytest.importorskip("numpy")
    for report in run().values():
        assert report["passed"] == {"raw": False, "checked": True}
        checked = report["summary"]["checked"]
        assert checked["fresh"]["n"] == 16
        assert checked["fresh"]["positive"] == 8
        assert checked["prior"]["n"] == 4
        assert checked["prior"]["recall_at_5"] is None
        assert report["summary"]["raw"]["prior"]["unsupported"] == 4
        for row in report["rows"]:
            assert not {"pier@r1", "hill@r1"} & {hit["label"] for hit in row["hits"]}


def test_unavailable_index_is_an_invalid_retrieval() -> None:
    engine = Mock(spec=NexRAG)
    engine.search_indexed.side_effect = IndexUnavailable("Index storage unavailable or busy.")
    probe = Probe("unit", "x", "Fare?", Claim("Garden ferry fare", "2026-06-04", 5, "USD"))
    row = observe(engine, "dense", HashEncoder(), {}, probe)
    assert row["retrieval_error"] == "Index storage unavailable or busy."
    assert row["hits"] is row["checked"] is None
    summary = summarize([row], "checked")
    assert summary["invalid_retrieval"] == 1
    assert summary["invalid_judge"] == summary["false_abstentions"] == 0
    assert not summary["passed"]
