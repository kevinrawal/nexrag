"""The opt-in SQLite index through the installed SDK surface."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from threading import Event

import pytest

from nexrag import AsyncNexRAG, NexRAG
from nexrag.v1 import ParseLimits, TextSource


class TransitEncoder:
    revision = "transit-v1"

    def encode(self, text: str) -> tuple[float, ...]:
        return (1.0, 0.0) if "tram" in text.lower() else (0.0, 1.0)


class InterruptedEncoder(TransitEncoder):
    def encode(self, text: str) -> tuple[float, ...]:
        raise RuntimeError("simulated interrupted build")


def test_default_catalog_can_be_reopened_and_search_still_uses_legacy_paths(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    from nexrag import CapabilityError, IndexUnavailable, SQLiteIndexProfile, SQLiteVectorProfile

    path = tmp_path / "catalog.db"
    with NexRAG(database=path) as original:
        receipt = original.ingest("Hill tram suspended", operation_key="tram")
        first = original.retrieve("tram")
        exact = original.search_exact("tram", strategy="lexical")
        with pytest.raises(CapabilityError):
            original.search_indexed("tram", strategy="lexical")

    profile = SQLiteIndexProfile("transit", TransitEncoder.revision, 2)
    vector_profile = SQLiteVectorProfile("transit", TransitEncoder.revision, 2)
    with NexRAG(database=path, index_profile=profile, vector_profile=vector_profile) as client:
        assert client.retrieve("tram").evidence == first.evidence
        assert (
            client.search_exact("tram", strategy="lexical").result.evidence == exact.result.evidence
        )
        dense = client.search_exact("tram", strategy="dense", encoder=TransitEncoder())
        assert dense.result.evidence[0].document_id == receipt.document_id
        lexical = client.search_indexed("tram", strategy="lexical", encoder=InterruptedEncoder())
        assert lexical.result.evidence == first.evidence
        assert lexical.branch_ranks == ((1, None),)
        with pytest.raises(IndexUnavailable):
            client.search_indexed("tram", encoder=TransitEncoder())
        assert client.build_index(TransitEncoder()).count == 1
        (indexed,) = client.search_indexed("tram", encoder=TransitEncoder()).result.evidence
        assert indexed.document_id == receipt.document_id


def test_indexed_dense_filter_and_sync_async_evidence_agree(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    from nexrag import IndexSnapshot, Region, SQLiteIndexProfile

    path = tmp_path / "catalog.db"
    profile = SQLiteIndexProfile("transit", TransitEncoder.revision, 2)
    encoder = TransitEncoder()
    with NexRAG(database=path, index_profile=profile) as client:
        first = client.ingest("Hill tram suspended", operation_key="tram", region=Region(4))
        second = client.ingest_source(
            TextSource("Hill tram suspended", source="transit desk"),
            operation_key="notice",
            region=Region(4),
        )
        client.ingest("Hill tram suspended", operation_key="other", region=Region(1))
        snapshot = client.build_index(encoder)
        assert isinstance(snapshot, IndexSnapshot)
        assert snapshot.count == 3
        assert snapshot.profile == profile
        expected = client.search_indexed("tram", encoder=encoder, region=Region(4))
        assert expected.branch_ranks == ((None, 1), (None, 2))
        assert (
            client.search_indexed("tram", encoder=encoder, region=Region(9)).result.evidence == ()
        )
        assert len(client.search_indexed("tram", encoder=encoder).result.evidence) == 3

    assert [
        (item.document_id, item.revision, item.position) for item in expected.result.evidence
    ] == sorted(
        [
            (first.document_id, first.active_revision, 0),
            (second.document_id, second.active_revision, 0),
        ]
    )
    (structured,) = (
        item for item in expected.result.evidence if item.document_id == second.document_id
    )
    assert (structured.source, structured.start, structured.end) == (
        "transit desk",
        0,
        len("Hill tram suspended"),
    )

    async def reopen() -> None:
        async with AsyncNexRAG(database=path, index_profile=profile) as client:
            actual = await client.search_indexed("tram", encoder=encoder, region=Region(4))
            assert actual.result.evidence == expected.result.evidence
            assert actual.branch_ranks == expected.branch_ranks

    asyncio.run(reopen())


def test_indexed_validation_happens_before_opening_sqlite(tmp_path: Path) -> None:
    from nexrag import CapabilityError, Region, Scope, SQLiteIndexProfile

    path = tmp_path / "absent.db"
    profile = SQLiteIndexProfile("transit", TransitEncoder.revision, 2)
    for database in (None, ":memory:"):
        with pytest.raises(CapabilityError):
            NexRAG(database=database, index_profile=profile)
    with pytest.raises(CapabilityError):
        NexRAG(
            database=path,
            scope=Scope("city", "transit", "tester"),
            policy=object(),
            index_profile=profile,
        )
    with pytest.raises(CapabilityError):
        NexRAG(database=path, index_profile="unknown")

    with NexRAG(database=path, index_profile=profile) as client:
        for strategy in ("hybrid", "unknown"):
            with pytest.raises(ValueError):
                client.search_indexed("tram", strategy=strategy, encoder=TransitEncoder())
        with pytest.raises(ValueError):
            client.search_indexed("tram", strategy="lexical", region=Region(1))
        with pytest.raises(ValueError):
            client.search_indexed("tram", encoder=TransitEncoder(), region=1)
        with pytest.raises(TypeError):
            client.search_indexed(
                "tram", encoder=TransitEncoder(), document_ids=frozenset({"tram"})
            )
        with pytest.raises(ValueError):
            client.search_indexed("tram")
    assert not path.exists()


def test_edit_delete_and_interrupted_rebuild_are_visible_across_clients(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    from nexrag import IndexUnavailable, Region, SQLiteIndexProfile

    path = tmp_path / "catalog.db"
    encoder = TransitEncoder()
    profile = SQLiteIndexProfile("transit", encoder.revision, 2)
    with (
        NexRAG(database=path, index_profile=profile) as reader,
        NexRAG(database=path) as writer,
    ):
        old = reader.ingest("Hill tram suspended", region=Region(4), operation_key="create")
        first = reader.build_index(encoder)
        with NexRAG(database=path, index_profile=replace(profile, encoder_id="other")) as wrong:
            with pytest.raises(IndexUnavailable):
                wrong.search_indexed("tram", encoder=encoder)
        new = writer.update(
            old.document_id,
            "Replacement bus running",
            expected_revision=old.active_revision,
            operation_key="replace",
        )
        assert reader.retrieve("bus").evidence[0].revision == new.active_revision
        with pytest.raises(IndexUnavailable):
            reader.search_indexed("tram", encoder=encoder, region=Region(4))
        with pytest.raises(RuntimeError, match="simulated interrupted build"):
            reader.build_index(InterruptedEncoder())
        with pytest.raises(IndexUnavailable):
            reader.search_indexed("bus", encoder=encoder, region=Region(4))

        fresh = reader.build_index(encoder)
        assert fresh.generation != first.generation
        (item,) = reader.search_indexed("bus", encoder=encoder, region=Region(4)).result.evidence
        assert (item.document_id, item.revision, item.position, item.text) == (
            old.document_id,
            new.active_revision,
            0,
            "Replacement bus running",
        )
        assert reader.cleanup_index()
        writer.delete(
            old.document_id, expected_revision=new.active_revision, operation_key="delete"
        )
        with pytest.raises(IndexUnavailable):
            reader.search_indexed("bus", encoder=encoder, region=Region(4))
        assert reader.build_index(encoder).count == 0
        assert reader.search_indexed("bus", encoder=encoder, region=Region(4)).result.evidence == ()


def test_indexed_build_leaves_the_exact_path_at_1000_passages(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    from nexrag.v1 import CapacityError, SQLiteIndexProfile

    encoder = TransitEncoder()
    profile = SQLiteIndexProfile("transit", encoder.revision, 2)
    with NexRAG(database=tmp_path / "catalog.db", index_profile=profile) as client:
        client.ingest_source(
            TextSource("x" * 1000, "thousand passages"),
            operation_key="thousand",
            limits=ParseLimits(chunk_chars=1),
        )
        assert len(client.search_exact("x", strategy="lexical").result.evidence) == 5
        client.ingest("x", operation_key="one-more")
        with pytest.raises(CapacityError):
            client.search_exact("x", strategy="lexical")
        assert client.build_index(encoder).count == 1001
        assert len(client.search_indexed("x", encoder=encoder).result.evidence) == 5


def test_restored_catalog_requires_explicit_reset_and_rebuild(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    from nexrag import IndexUnavailable, Region, SQLiteIndexProfile

    path = tmp_path / "catalog.db"
    backup = tmp_path / "backup.db"
    encoder = TransitEncoder()
    profile = SQLiteIndexProfile("transit", encoder.revision, 2)
    with NexRAG(database=path, index_profile=profile) as client:
        first = client.ingest("Hill tram", operation_key="hill", region=Region(4))
        generation = client.build_index(encoder)
    copyfile(path, backup)

    async def update_region() -> None:
        assert first.active_revision is not None
        async with AsyncNexRAG(database=path, index_profile=profile) as client:
            updated = await client.update(
                first.document_id,
                expected_revision=first.active_revision,
                operation_key="move",
                region=Region(5),
            )
            await client.build_index(encoder)
            assert (
                await client.search_indexed("tram", encoder=encoder, region=Region(4))
            ).result.evidence == ()
            current = await client.search_indexed("tram", encoder=encoder, region=Region(5))
            assert current.result.evidence[0].revision == updated.active_revision

    asyncio.run(update_region())
    copyfile(backup, path)
    with NexRAG(database=path, index_profile=profile) as restoring:
        restoring.reset_index_after_restore()
        with pytest.raises(IndexUnavailable):
            restoring.search_indexed("tram", encoder=encoder)
        assert restoring.build_index(encoder).generation != generation.generation
        assert restoring.cleanup_index()
        result = restoring.search_indexed("tram", encoder=encoder, region=Region(4))
        assert result.result.evidence[0].revision == first.active_revision


def test_edit_during_sdk_search_fails_closed(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    from nexrag import IndexUnavailable, SQLiteIndexProfile

    path = tmp_path / "catalog.db"
    profile = SQLiteIndexProfile("transit", TransitEncoder.revision, 2)
    entered, resume = Event(), Event()

    class WaitingEncoder(TransitEncoder):
        def encode(self, text: str) -> tuple[float, ...]:
            entered.set()
            assert resume.wait(10)
            return super().encode(text)

    with (
        NexRAG(database=path, index_profile=profile) as reader,
        NexRAG(database=path) as writer,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        old = reader.ingest("Hill tram", operation_key="hill")
        assert old.active_revision is not None
        reader.build_index(TransitEncoder())
        pending = pool.submit(reader.search_indexed, "tram", encoder=WaitingEncoder())
        try:
            assert entered.wait(10)
            new = writer.update(
                old.document_id,
                "Hill bus",
                expected_revision=old.active_revision,
                operation_key="replace",
            )
        finally:
            resume.set()
        with pytest.raises(IndexUnavailable):
            pending.result(timeout=10)
        reader.build_index(TransitEncoder())
        refreshed = reader.search_indexed("bus", encoder=TransitEncoder()).result.evidence
        assert [item.revision for item in refreshed] == [new.active_revision]
