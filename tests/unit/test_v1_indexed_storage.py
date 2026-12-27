"""Private public-SQLite dense generation contracts."""

import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from nexrag.v1 import _indexed
from nexrag.v1._catalog import Catalog
from nexrag.v1._indexed import IndexUnavailable, Region, SQLiteIndex, SQLiteIndexProfile
from nexrag.v1._vector_reuse import SQLiteVectorProfile
from nexrag.v1.contracts import CapabilityError, OperationConflictError
from nexrag.v1.sources import Chunk

PROFILE = SQLiteIndexProfile("example", "r1", 2)


class Encoder:
    revision = "r1"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def encode(self, text: str) -> tuple[float, ...]:
        self.calls.append(text)
        return (0.0, 1.0) if text == "other" else (1.0, 0.0)


@pytest.fixture
def catalog(tmp_path: Path) -> Catalog:
    return Catalog(tmp_path / "catalog.db", create=True)


def test_occurrences_regions_and_independent_vector_reuse(catalog: Catalog) -> None:
    client = Catalog(catalog._path, vector_profile=SQLiteVectorProfile("example", "r1", 2))
    index = SQLiteIndex(client, PROFILE)
    encoder = Encoder()
    with pytest.raises(IndexUnavailable):
        index.search("query", encoder=encoder)
    chunks = (Chunk("same", 1, 2, 6), Chunk("same", 2, 0, 4))
    a = client.ingest_chunks(chunks, "digest", source="book", operation_key="a", region=3)
    b = client.ingest("same", operation_key="b", region=3)
    client.ingest("other", operation_key="c")
    snapshot = index.build(encoder)
    assert snapshot.count == 4 and snapshot.version.epoch == 3
    assert snapshot.profile == PROFILE
    assert len(encoder.calls) == 4
    result = index.search("query", encoder=encoder, region=Region(3), top_k=2)
    assert result.branch_ranks == ((None, 1), (None, 2))
    assert [(row.document_id, row.position) for row in result.result.evidence] == sorted(
        [(a.document_id, 0), (a.document_id, 1), (b.document_id, 0)]
    )[:2]
    rows = index.search("query", encoder=encoder).result.evidence
    assert [item.score for item in rows] == [1, 1, 1, 0]
    assert [
        (item.page, item.start, item.end, item.source)
        for item in rows
        if item.document_id == a.document_id
    ] == [(1, 2, 6, "book"), (2, 0, 4, "book")]
    assert index.search("query", encoder=encoder, region=Region(9)).result.evidence == ()
    assert encoder.calls[4:] == ["query", "query"]
    assert client.purge_vectors() == 0
    assert len(client.retrieve("same").evidence) == 3


def test_region_move_receipt_and_legacy_writes(catalog: Catalog) -> None:
    encoder = Encoder()
    index = SQLiteIndex(catalog, PROFILE)
    old = catalog.ingest("old", operation_key="a")
    assert old.active_revision
    index.build(encoder)
    assert catalog.ingest("old", operation_key="a") == old
    with pytest.raises(OperationConflictError):
        catalog.ingest("old", operation_key="a", region=0)
    moved = catalog.update(
        old.document_id, None, region=0, expected_revision=old.active_revision, operation_key="b"
    )
    assert moved.active_revision
    with pytest.raises(IndexUnavailable):
        index.search("query", encoder=encoder)
    index.build(encoder)
    assert (
        index.search("query", region=Region(0), encoder=encoder).result.evidence[0].revision
        == moved.active_revision
    )
    legacy = Catalog(catalog._path)
    edit = legacy.update(
        old.document_id, "other", expected_revision=moved.active_revision, operation_key="c"
    )
    assert edit.active_revision
    with pytest.raises(IndexUnavailable):
        index.search("query", encoder=encoder)
    index.build(encoder)
    assert (
        index.search("query", region=Region(0), encoder=encoder).result.evidence[0].text == "other"
    )
    legacy.delete(old.document_id, expected_revision=edit.active_revision, operation_key="d")
    with pytest.raises(IndexUnavailable):
        index.search("query", encoder=encoder)
    assert index.build(encoder).count == 0
    assert index.search("query", encoder=encoder).underfilled


@pytest.mark.parametrize("value", [-1, 2**63, True, 0.5, "2", {"region": 2}])
def test_reject_invalid_predicate(catalog: Catalog, value: object) -> None:
    with pytest.raises(ValueError):
        catalog.ingest("old", operation_key="a", region=value)
    with pytest.raises(ValueError):
        SQLiteIndex(catalog, PROFILE).search("query", encoder=Encoder(), region=value)


@pytest.mark.parametrize("vector", [(1.0,), (float("nan"), 1.0), (0, 0), (True, 1)])
def test_profile_and_vector_validation(catalog: Catalog, vector: tuple[float, ...]) -> None:
    class Invalid(Encoder):
        def encode(self, text: str) -> tuple[float, ...]:
            return vector

    catalog.ingest("old", operation_key="a")
    index = SQLiteIndex(catalog, PROFILE)
    with pytest.raises(ValueError):
        index.build(Invalid())
    index.build(Encoder())
    with pytest.raises(ValueError):
        index.search("query", encoder=Invalid())
    with pytest.raises(IndexUnavailable):
        SQLiteIndex(catalog, SQLiteIndexProfile("another", "r1", 2)).search(
            "query", encoder=Encoder()
        )
    with pytest.raises(ValueError):
        SQLiteIndex(catalog, SQLiteIndexProfile("another", "r2", 2)).build(Encoder())


@pytest.mark.parametrize("fault", ["fence", "epoch", "readback", "publishing"])
def test_publish_guards(catalog: Catalog, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    catalog.ingest("old", operation_key="a")
    index = SQLiteIndex(catalog, PROFILE)

    def race(point: str) -> None:
        if point == ("publishing" if fault == "publishing" else "staged"):
            assert not index.cleanup()
            monkeypatch.setattr(_indexed, "_checkpoint", lambda _: None)
            if fault == "fence":
                index.build(Encoder())
            elif fault == "epoch":
                catalog.ingest("other", operation_key="b")
            elif fault == "readback":
                next(index._root.glob("*.f32")).write_bytes(bytes(8))
            else:
                raise InterruptedError()

    monkeypatch.setattr(_indexed, "_checkpoint", race)
    with pytest.raises(IndexUnavailable):
        index.build(Encoder())
    if fault == "fence":
        assert index.search("query", encoder=Encoder()).result.evidence
    else:
        with pytest.raises(IndexUnavailable):
            index.search("query", encoder=Encoder())
    assert index.cleanup()
    assert len(list(index._root.glob("*.f32"))) == int(fault == "fence")


@pytest.mark.parametrize("fault", ["missing", "corrupt", "members", "region", "position"])
def test_verified_reopen_and_recovery(catalog: Catalog, fault: str) -> None:
    catalog.ingest("old", operation_key="a", region=0)
    index = SQLiteIndex(catalog, PROFILE)
    snapshot = index.build(Encoder())
    path = index._root / (snapshot.generation + ".f32")
    assert index.search("query", encoder=Encoder()).result.evidence
    if fault == "missing":
        path.unlink()
    elif fault == "corrupt":
        path.write_bytes(bytes(8))
    else:
        with catalog._transaction(write=True) as db:
            db.execute(
                {
                    "members": "UPDATE dense_index SET members=NULL",
                    "region": "UPDATE index_regions SET region=1",
                    "position": "UPDATE passages SET position=7",
                }[fault]
            )
    with pytest.raises(IndexUnavailable):
        SQLiteIndex(Catalog(catalog._path), PROFILE).search("query", encoder=Encoder())
    index.build(Encoder())
    assert index.cleanup() and not path.exists()
    assert index.search("query", encoder=Encoder()).result.evidence


def test_offline_restore(catalog: Catalog) -> None:
    catalog.ingest("old", operation_key="a")
    index = SQLiteIndex(catalog, PROFILE)
    index.build(Encoder())
    backup = catalog._path.with_suffix(".backup")
    shutil.copyfile(catalog._path, backup)
    catalog.ingest("later", operation_key="b")
    index.build(Encoder())
    shutil.copyfile(backup, catalog._path)
    restored = SQLiteIndex(Catalog(catalog._path), PROFILE)
    restored.reset_after_restore()
    with pytest.raises(IndexUnavailable):
        restored.search("query", encoder=Encoder())
    assert restored.build(Encoder()).count == 1
    assert restored.cleanup()


def test_busy_and_handoff(catalog: Catalog, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog.ingest("old", operation_key="a")
    index = SQLiteIndex(catalog, PROFILE)
    index.build(Encoder())
    connect = sqlite3.connect

    def immediate(*args, **kwargs):
        kwargs["timeout"] = 0
        return connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", immediate)
    with closing(connect(catalog._path)) as db:
        db.execute("BEGIN IMMEDIATE")
        with pytest.raises(IndexUnavailable):
            index.search("query", encoder=Encoder())

    def alter(point: str) -> None:
        if point == "ranked":
            assert not index.cleanup()
            with catalog._transaction(write=True) as db:
                db.execute("UPDATE dense_index SET members=NULL")

    monkeypatch.setattr(_indexed, "_checkpoint", alter)
    with pytest.raises(IndexUnavailable):
        index.search("query", encoder=Encoder())


def test_optional_dependency(catalog: Catalog, monkeypatch: pytest.MonkeyPatch) -> None:
    def absent(name: str) -> None:
        raise ImportError(name)

    monkeypatch.setattr(_indexed, "import_module", absent)
    index = SQLiteIndex(catalog, PROFILE)
    with pytest.raises(CapabilityError):
        index.build(Encoder())
    assert catalog.retrieve("query").evidence == ()


def test_encoder_io_is_not_storage_failure(catalog: Catalog) -> None:
    class Broken(Encoder):
        def encode(self, text: str) -> tuple[float, ...]:
            raise OSError("encoder model unavailable")

    catalog.ingest("old", operation_key="a")
    index = SQLiteIndex(catalog, PROFILE)
    with pytest.raises(OSError, match="encoder model"):
        index.build(Broken())
    index.build(Encoder())
    with pytest.raises(OSError, match="encoder model"):
        index.search("query", encoder=Broken())
    assert index.search("query", encoder=Broken(), region=Region(99)).underfilled


def test_ranked_reader_rechecks_epoch_and_pins_retired_generation(
    catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = catalog.ingest("old", operation_key="a")
    assert item.active_revision
    index = SQLiteIndex(catalog, PROFILE)
    snapshot = index.build(Encoder())
    old = index._root / (snapshot.generation + ".f32")

    def replace(point: str) -> None:
        if point == "ranked":
            other = Catalog(catalog._path)
            other.update(
                item.document_id, "other", expected_revision=item.active_revision, operation_key="b"
            )
            writer = SQLiteIndex(other, PROFILE)
            writer.build(Encoder())
            assert not writer.cleanup() and old.exists()

    monkeypatch.setattr(_indexed, "_checkpoint", replace)
    with pytest.raises(IndexUnavailable):
        index.search("query", encoder=Encoder())
    assert index.cleanup() and not old.exists()
