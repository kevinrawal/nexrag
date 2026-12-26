"""Regression coverage for snapshot acquisition, encoding and result handoff."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from nexrag.v1 import NexRAG, ScopeChangedError


class CountingEncoder:
    revision = "fixture-v1"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def encode(self, text: str) -> tuple[float, ...]:
        self.calls.append(text)
        return (1.0, 0.0) if "Paris" in text else (0.0, 1.0)


def test_default_exact_search_keeps_filtered_rows_and_encoder_call_counts(tmp_path: Path) -> None:
    encoder = CountingEncoder()
    with NexRAG(database=tmp_path / "catalog.db") as engine:
        paris = engine.ingest("Paris guide", source="guide", operation_key="paris")
        berlin = engine.ingest("Berlin guide", source="guide", operation_key="berlin")
        engine.ingest("Paris express", source="other", operation_key="excluded")

        first = engine.search_exact("Paris", encoder=encoder, source="guide")
        second = engine.search_exact("Paris", encoder=encoder, source="guide")
        assert first.result.evidence == second.result.evidence
        assert first.branch_ranks == second.branch_ranks == ((1, 1), (None, 2))
        assert [item.document_id for item in first.result.evidence] == [
            paris.document_id,
            berlin.document_id,
        ]
        assert encoder.calls[-1] == encoder.calls[2] == "Paris"
        assert (
            sorted(encoder.calls[:2])
            == sorted(encoder.calls[3:5])
            == [
                "Berlin guide",
                "Paris guide",
            ]
        )
        assert len(encoder.calls) == 6

        empty = engine.search_exact("Paris", encoder=encoder, document_ids=frozenset())
        assert empty.result.evidence == ()
        lexical = engine.search_exact("Paris", strategy="lexical", encoder=encoder, source="guide")
        assert [item.document_id for item in lexical.result.evidence] == [paris.document_id]
        assert len(encoder.calls) == 6


def test_encoder_can_write_during_search_and_freshness_rejects_result(tmp_path: Path) -> None:
    database = tmp_path / "catalog.db"
    with (
        NexRAG(database=database) as reader,
        NexRAG(database=database) as writer,
        ThreadPoolExecutor(max_workers=1) as workers,
    ):
        reader.ingest("Paris guide", operation_key="paris")

        class WritingEncoder(CountingEncoder):
            def encode(self, text: str) -> tuple[float, ...]:
                if text == "Paris":
                    workers.submit(writer.ingest, "Berlin guide", operation_key="berlin").result(
                        timeout=10
                    )
                return super().encode(text)

        encoder = WritingEncoder()
        with pytest.raises(ScopeChangedError, match="public search snapshot"):
            reader.search_exact("Paris", encoder=encoder)
        assert encoder.calls == ["Paris guide", "Paris"]
        assert writer.receipt("berlin") is not None
