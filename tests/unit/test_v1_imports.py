"""Structured source publication across the parser, catalog and SDK."""

import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from nexrag.v1 import (
    CapabilityError,
    CapacityError,
    FileSource,
    NexRAG,
    OperationConflictError,
    Page,
    ParseLimits,
    Settings,
    TextSource,
)


class Chapters:
    def __init__(self, page: int = 2) -> None:
        self.page = page

    def parse(self, data: bytes, *, source: str, limits: ParseLimits):
        yield Page(data.decode(), self.page)
        yield Page("Rome", self.page + 1)


def test_durable_provenance_and_key_across_parser_changes(tmp_path: Path) -> None:
    settings = Settings(database=tmp_path / "guide.db", limits=ParseLimits(chunk_chars=6))
    item = TextSource("Paris Paris", "manual")
    with settings.build() as client:
        first = client.ingest_source(item, parser=Chapters(), operation_key="guide")
        assert first.active_revision
        with pytest.raises(OperationConflictError):
            client.ingest_source(item, parser=Chapters(3), operation_key="guide")
        client.update(
            first.document_id,
            expected_revision=first.active_revision,
            source="atlas",
            operation_key="rename",
        )
    with settings.build() as reopened:
        assert reopened.ingest_source(item, parser=Chapters(), operation_key="guide") == first
        hits = sorted(reopened.retrieve("Paris Rome").evidence, key=lambda h: h.position)
        assert [(h.text, h.page, h.start, h.end) for h in hits] == [
            ("Paris ", 2, 0, 6),
            ("Paris", 2, 6, 11),
            ("Rome", 3, 0, 4),
        ]
        assert all(h.source == "atlas" for h in hits)


def test_batch_resumes_without_duplicating_successes(tmp_path: Path) -> None:
    path = tmp_path / "trains.txt"
    items = [("a", TextSource("Paris", "manual")), ("b", FileSource(path))]
    settings = Settings(database=tmp_path / "guide.db")
    with settings.build() as client:
        a, b = client.ingest_batch(items)
        assert a.receipt and not a.error
        assert b.error and not b.receipt
        assert client.receipt("b") is None
        with pytest.raises(CapacityError):
            client.ingest_batch(items * 17)
        with pytest.raises(ValueError):
            client.ingest_batch(items * 2)
    path.write_text("Berlin")

    async def verify() -> None:
        async with settings.build_async() as client:
            success, recovered = await client.ingest_batch(items)
            assert success == a and recovered.receipt
            assert len((await client.retrieve("Paris Berlin")).evidence) == 2

    asyncio.run(verify())


def test_limits_cannot_be_widened(tmp_path: Path) -> None:
    source = TextSource("Paris", "manual")
    with NexRAG() as memory, pytest.raises(CapabilityError):
        memory.ingest_source(source, operation_key="create")
    with NexRAG(database=tmp_path / "guide.db", limits=ParseLimits(max_chars=4)) as client:
        with pytest.raises(CapacityError):
            client.ingest_source(source, operation_key="create", limits=ParseLimits(max_chars=10))
        assert client.receipt("create") is None
    with NexRAG(database=tmp_path / "guide.db", limits=ParseLimits(max_chars=100000)) as client:
        with pytest.raises(CapacityError):
            client.ingest_source(TextSource("a" * 65537, "a"), operation_key="big")


def test_upgrade_retains_old_rows_and_receipts(tmp_path: Path) -> None:
    path = tmp_path / "catalog.db"
    with NexRAG(database=path) as client:
        first = client.ingest("Paris", operation_key="create")
    with closing(sqlite3.connect(path)) as db, db:
        for col in ("page", "start_offset", "end_offset"):
            db.execute(f"ALTER TABLE passages DROP COLUMN {col}")
        db.execute("PRAGMA user_version = 1")
    with NexRAG(database=path) as client:
        assert first == client.ingest("Paris", operation_key="create")
        assert client.retrieve("Paris").evidence[0].page is None
        client.ingest_source(
            TextSource("Rome", "guide"), parser=Chapters(), operation_key="chapters"
        )
        assert client.retrieve("Rome").evidence[0].page == 2


def test_different_bytes_with_same_extraction_conflict(tmp_path: Path) -> None:
    class Constant:
        def parse(self, data: bytes, *, source: str, limits: ParseLimits):
            yield Page("same text")

    with NexRAG(database=tmp_path / "guide.db") as client:
        client.ingest_source(TextSource("first", "guide"), parser=Constant(), operation_key="op")
        with pytest.raises(OperationConflictError):
            client.ingest_source(
                TextSource("second", "guide"), parser=Constant(), operation_key="op"
            )
