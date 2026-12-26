"""Offline tests of the optional SQLite vector store."""

import math
import sqlite3
import struct
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest

from nexrag.v1 import CapabilityError, ScopeChangedError
from nexrag.v1._catalog import Catalog
from nexrag.v1._sqlite_vectors import SQLiteVectorStore
from nexrag.v1._vector_reuse import (
    CatalogVersion,
    SQLiteVectorProfile,
    Vector,
    VectorKey,
    VectorStoreError,
)

_PROFILE = SQLiteVectorProfile("fixture", "v1", 2)
_VECTOR = (-0.0, 1.0000000000000002)


@pytest.fixture
def catalog(tmp_path: Path) -> Catalog:
    catalog = Catalog(tmp_path / "catalog.sqlite", create=True)
    catalog.ingest("first passage", operation_key="first")
    catalog.ingest("second passage", operation_key="second")
    return catalog


def _store(catalog: Catalog) -> SQLiteVectorStore:
    return SQLiteVectorStore(lambda write: catalog._transaction(write=write))


def _keys(catalog: Catalog) -> tuple[CatalogVersion, tuple[VectorKey, ...]]:
    snapshot = catalog._exact_snapshot(None, None, None)
    keys = tuple(
        VectorKey.from_passage(snapshot.version.incarnation, item, _PROFILE, item.text)
        for item in snapshot.evidence
    )
    return snapshot.version, keys


def _raw_count(catalog: Catalog) -> int:
    with catalog._transaction() as db:
        return db.execute("SELECT count(*) FROM vector_cache_v1").fetchone()[0]


def test_lazy_schema_reopen_and_isolation(catalog: Catalog, tmp_path: Path) -> None:
    store = _store(catalog)
    version, keys = _keys(catalog)
    path = tmp_path / "catalog.sqlite"
    with catalog._transaction() as db:
        schema = db.execute("SELECT name FROM sqlite_schema ORDER BY name").fetchall()
        header = [
            db.execute(f"PRAGMA {name}").fetchone() for name in ("application_id", "user_version")
        ]
    assert all("vector_cache" not in name for (name,) in schema)

    assert store.lookup(version, keys) == {}
    store.publish(version, {keys[0]: _VECTOR}, max_entries=10)
    reopened = Catalog(path)
    with reopened._transaction() as db:
        assert [
            db.execute(f"PRAGMA {name}").fetchone() for name in ("application_id", "user_version")
        ] == header
        assert (
            db.execute(
                "SELECT name FROM sqlite_schema WHERE name NOT LIKE '%vector_cache%' ORDER BY name"
            ).fetchall()
            == schema
        )
    retrieved = _store(reopened).lookup(version, keys)[keys[0]]
    assert struct.pack("<2d", *retrieved) == struct.pack("<2d", *_VECTOR)
    assert math.copysign(1, retrieved[0]) == -1

    other = Catalog(tmp_path / "other.sqlite", create=True)
    other_version, _ = _keys(other)
    assert _store(other).lookup(other_version, keys) == {}
    with pytest.raises(ScopeChangedError):
        _store(other).lookup(version, keys)
    assert _store(reopened).purge(version.incarnation) == 1
    assert store.purge(version.incarnation) == 0


def test_stale_replacement_deletion_and_cleanup(catalog: Catalog) -> None:
    store = _store(catalog)
    version, (first, second) = _keys(catalog)
    store.publish(version, {first: _VECTOR, second: _VECTOR}, max_entries=2)
    updated = catalog.update(
        first.document_id, "replacement", expected_revision=first.revision, operation_key="update"
    )
    with pytest.raises(ScopeChangedError):
        store.lookup(version, (first,))
    with pytest.raises(ScopeChangedError):
        store.publish(version, {first: _VECTOR}, max_entries=2)
    current, keys = _keys(catalog)
    replacement = next(key for key in keys if key.revision == updated.active_revision)
    assert store.lookup(current, (first, second, replacement)) == {second: _VECTOR}
    for stale in (
        first,
        replace(replacement, position=1),
        replace(replacement, approved_input_digest=b"x" * 32),
    ):
        with pytest.raises(ScopeChangedError):
            store.publish(current, {replacement: _VECTOR, stale: _VECTOR}, max_entries=2)
        assert store.lookup(current, (replacement,)) == {}
    catalog.delete(second.document_id, expected_revision=second.revision, operation_key="delete")
    current, _ = _keys(catalog)
    store.publish(current, {replacement: _VECTOR}, max_entries=2)
    assert store.lookup(current, (first, second, replacement)) == {replacement: _VECTOR}
    assert _raw_count(catalog) == 1


def test_rotation_and_capacity_use_publication_recency(catalog: Catalog) -> None:
    store = _store(catalog)
    version, (first, second) = _keys(catalog)
    rotated = replace(first, encoder_revision="v2")
    store.publish(version, {first: _VECTOR}, max_entries=3)
    store.publish(version, {second: _VECTOR}, max_entries=3)
    assert store.lookup(version, (first, rotated)) == {first: _VECTOR}
    store.publish(version, {rotated: _VECTOR}, max_entries=2)
    assert store.lookup(version, (first, second, rotated)) == {second: _VECTOR, rotated: _VECTOR}


@pytest.mark.parametrize("invalid", [(0.0, 0.0), (1.0,), (float("nan"), 1.0), (1.0, float("inf"))])
def test_invalid_encodings_leave_batch_unpublished(catalog: Catalog, invalid: Vector) -> None:
    store = _store(catalog)
    version, (first, second) = _keys(catalog)
    with pytest.raises(ValueError):
        store.publish(version, {first: _VECTOR, second: invalid}, max_entries=2)
    assert store.lookup(version, (first, second)) == {}


@pytest.mark.parametrize(
    "payload",
    [
        b"invalid length",
        struct.pack("<2d", 0, 0),
        struct.pack("<2d", float("inf"), 1),
        "invalid type",
    ],
)
def test_corrupt_payload_raises_and_purge_recovers(catalog: Catalog, payload: bytes | str) -> None:
    store = _store(catalog)
    version, keys = _keys(catalog)
    store.publish(version, {key: _VECTOR for key in keys}, max_entries=2)
    with catalog._transaction(write=True) as db:
        db.execute(
            "UPDATE vector_cache_v1 SET vector = ? WHERE document_id = ?",
            (payload, keys[0].document_id),
        )
    assert store.lookup(version, keys[1:]) == {keys[1]: _VECTOR}
    with pytest.raises(VectorStoreError, match="Corrupt"):
        store.lookup(version, keys)
    assert store.purge(version.incarnation) == 2
    assert store.lookup(version, keys) == {}


def test_unknown_schema_left_intact(catalog: Catalog) -> None:
    store = _store(catalog)
    version, keys = _keys(catalog)
    with catalog._transaction(write=True) as db:
        db.execute("CREATE TABLE vector_cache_v1 (foreign_data TEXT)")
        db.execute("INSERT INTO vector_cache_v1 VALUES ('keep')")
    with pytest.raises(VectorStoreError, match="Incompatible"):
        store.lookup(version, keys)
    with pytest.raises(VectorStoreError, match="Incompatible"):
        store.publish(version, {keys[0]: _VECTOR}, max_entries=1)
    with pytest.raises(VectorStoreError, match="Incompatible"):
        store.purge(version.incarnation)
    with catalog._transaction() as db:
        assert db.execute("SELECT foreign_data FROM vector_cache_v1").fetchall() == [("keep",)]
    assert len(catalog._exact_snapshot(None, None, None).evidence) == 2


def test_failed_publication_rolls_back_inserts_and_eviction(catalog: Catalog) -> None:
    store = _store(catalog)
    version, (first, second) = _keys(catalog)
    store.publish(version, {first: _VECTOR}, max_entries=2)

    @contextmanager
    def interrupted(write: bool) -> Iterator[sqlite3.Connection]:
        with catalog._transaction(write=write) as db:
            yield db
            raise sqlite3.OperationalError("injected I/O fault before commit")

    with pytest.raises(VectorStoreError):
        SQLiteVectorStore(interrupted).publish(version, {second: _VECTOR}, max_entries=1)
    assert store.lookup(version, (first, second)) == {first: _VECTOR}
    assert _raw_count(catalog) == 1


def test_concurrent_publications_keep_capacity(catalog: Catalog) -> None:
    store = _store(catalog)
    version, keys = _keys(catalog)
    ready = Barrier(2)

    def publish(key: VectorKey) -> None:
        ready.wait(timeout=5)
        store.publish(version, {key: _VECTOR}, max_entries=1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        one, two = [pool.submit(publish, key) for key in keys]
        one.result(timeout=10)
        two.result(timeout=10)
    assert len(store.lookup(version, keys)) == _raw_count(catalog) == 1


def test_replaced_catalog_error_is_preserved(catalog: Catalog, tmp_path: Path) -> None:
    store = _store(catalog)
    version, keys = _keys(catalog)
    Catalog(tmp_path / "replacement.sqlite", create=True)
    (tmp_path / "replacement.sqlite").replace(tmp_path / "catalog.sqlite")
    with pytest.raises(CapabilityError, match="replaced"):
        store.lookup(version, keys)


def test_offline_vector_store_footprint(tmp_path: Path) -> None:
    """Run with pytest -s to print the file sizes for 1000 binary64 vectors."""
    path = tmp_path / "footprint.sqlite"
    catalog = Catalog(path, create=True)
    catalog.ingest("\n\n".join(f"passage {i}" for i in range(1_000)), operation_key="corpus")
    snapshot = catalog._exact_snapshot(None, None, None)
    profile = SQLiteVectorProfile("offline", "v1", 384)
    vector = (1.0,) * profile.dimensions
    entries = {
        VectorKey.from_passage(snapshot.version.incarnation, item, profile, item.text): vector
        for item in snapshot.evidence
    }
    before = path.stat().st_size
    store = _store(catalog)
    store.publish(snapshot.version, entries, max_entries=1_000)
    after = path.stat().st_size
    assert len(entries) == _raw_count(catalog) == 1_000
    reopened = _store(Catalog(path))
    assert reopened.lookup(snapshot.version, tuple(entries)) == entries
    assert reopened.purge(snapshot.version.incarnation) == len(entries)
    print(
        f"catalog before: {before:,} bytes; populated: {after:,} bytes; "
        f"increase: {after - before:,} bytes; after purge: {path.stat().st_size:,} bytes; "
        f"vector payload: {len(entries) * profile.dimensions * 8:,} bytes"
    )
