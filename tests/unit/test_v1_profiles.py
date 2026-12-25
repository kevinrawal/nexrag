"""Public boundary between ephemeral and durable retrieval."""

from pathlib import Path

import pytest

from nexrag.v1 import CapabilityError, CatalogError, NexRAG


@pytest.mark.parametrize("database", ["", ":memory:", Path(":memory:")])
def test_durable_profile_requires_file(database: str | Path) -> None:
    with pytest.raises(ValueError):
        NexRAG(database=database)


def test_ephemeral_engine_rejects_durability_options() -> None:
    with NexRAG() as engine:
        item = engine.ingest("Paris")
        revision = item.active_revision
        assert revision
        with pytest.raises(ValueError):
            engine.update(item.document_id, expected_revision=revision)
        with pytest.raises(CapabilityError):
            engine.delete(item.document_id, expected_revision=revision, operation_key="remove")
        assert engine.retrieve("Paris").evidence[0].revision == revision


def test_only_create_can_initialize_database(tmp_path: Path) -> None:
    path = tmp_path / "missing.db"
    with NexRAG(database=path) as client:
        with pytest.raises(CapabilityError):
            client.receipt("key")
        with pytest.raises(CapabilityError):
            client.retrieve("test")
        with pytest.raises(CapabilityError):
            client.delete("unknown", expected_revision="r1", operation_key="key")
        with pytest.raises(ValueError):
            client.ingest("missing key")
        assert not path.exists()
        item = client.ingest("test", operation_key="key")
        assert client.receipt("key") == item


def test_removed_database_is_not_recreated(tmp_path: Path) -> None:
    path = tmp_path / "catalog.db"
    with NexRAG(database=path) as client:
        client.ingest("Paris", operation_key="create")
        path.unlink()
        with pytest.raises(CatalogError):
            client.receipt("create")
        assert not path.exists()


def test_cold_start_retries_transient_wal_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    from nexrag.v1 import _catalog

    attempts = 0
    initialize = _catalog._initialize

    def busy_once(path: Path, *, create: bool, binding=None) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            exc = sqlite3.OperationalError("busy")
            exc.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise exc
        return initialize(path, create=create, binding=binding)

    monkeypatch.setattr(_catalog, "_initialize", busy_once)
    with NexRAG(database=tmp_path / "new.db") as client:
        receipt = client.ingest("Paris", operation_key="first")
        assert receipt == client.receipt("first")
    assert attempts == 2
