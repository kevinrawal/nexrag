"""Freeze the public SQLite exact retrieval costs on a synthetic catalog."""

from examples.benchmark_exact import SIZES, STRATEGIES, benchmark_catalog, capacity_probe


def test_exact_baseline_matrix(tmp_path):
    for size in SIZES:
        result = benchmark_catalog(tmp_path / f"exact-{size}.sqlite", size, seed=105, samples=2)
        assert result["disk_bytes"] > 0
        assert result["setup"]["encoding_calls"] == {"query": 0, "document": 0}
        rows = result["measurements"]
        assert {(row["scenario"], row["strategy"]) for row in rows} == {
            (case, strategy) for case in ("ties", "filtered", "empty") for strategy in STRATEGIES
        }
        for row in rows:
            eligible = row["eligible_passages"]
            if row["scenario"] == "ties":
                assert eligible == size
                assert len(row["ordered_hits"]) == 5
            elif row["scenario"] == "filtered":
                assert 0 < eligible < size
            else:
                assert eligible == 0
                assert row["ordered_hits"] == []
            for phase, multiplier in (("cold", 1), ("warm", 2)):
                calls = row[phase]["encoding_calls"]
                if row["strategy"] == "lexical" or eligible == 0:
                    assert calls == {"query": 0, "document": 0}
                else:
                    assert calls == {"query": multiplier, "document": eligible * multiplier}


def test_capacity_is_reported_before_encoding(tmp_path):
    result = capacity_probe(tmp_path / "exact-1001.sqlite", seed=105)
    assert result["passages"] == 1_001
    assert [row["strategy"] for row in result["outcomes"]] == list(STRATEGIES)
    for row in result["outcomes"]:
        assert row["outcome"] == "CapacityError"
        assert row["cold"]["encoding_calls"] == {"query": 0, "document": 0}


def test_catalog_replay_preserves_real_identities_revisions_and_scores(tmp_path):
    path = tmp_path / "exact-10.sqlite"
    original = benchmark_catalog(path, 10, seed=105, samples=1)
    replay = benchmark_catalog(path, 10, seed=105, samples=1)
    assert original["setup_mode"] == "create"
    assert replay["setup_mode"] == "replay"
    assert replay["disk_bytes"] == original["disk_bytes"]
    assert [row["ordered_hits"] for row in replay["measurements"]] == [
        row["ordered_hits"] for row in original["measurements"]
    ]
