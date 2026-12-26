"""Real PostgreSQL qualification. No application DSN or shared database is used."""

import asyncio
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from typing import Any
from uuid import uuid4

import pytest

from nexrag.v1 import (
    CapabilityError,
    CatalogError,
    Chunk,
    DocumentNotFoundError,
    OperationConflictError,
    RevisionConflictError,
    WriteReceipt,
    postgres,
)
from nexrag.v1.postgres import PostgresCatalog


@pytest.fixture(scope="module")
def cluster() -> Iterator[str]:
    pgserver = pytest.importorskip("pgserver")
    pytest.importorskip("psycopg")
    with TemporaryDirectory() as root:
        with pgserver.get_server(Path(root) / "db") as server:
            yield server.get_uri()


def _database(cluster: str) -> str:
    import psycopg

    name = "test_" + uuid4().hex
    with psycopg.connect(cluster, autocommit=True) as admin:
        assert admin.execute("SHOW listen_addresses").fetchone() == ("",)
        admin.execute(psycopg.sql.SQL("CREATE DATABASE {}").format(psycopg.sql.Identifier(name)))
    return psycopg.conninfo.make_conninfo(cluster, dbname=name)


@pytest.fixture
def dsn(cluster: str) -> str:
    return _database(cluster)


def test_separate_processes_and_exact_membership(dsn: str) -> None:
    import psycopg

    indexer = """
import sys, psycopg
from nexrag.v1 import Chunk
from nexrag.v1.postgres import PostgresCatalog
with psycopg.connect(sys.argv[1]) as db:
    catalog = PostgresCatalog(db, create=True)
    chunks = (Chunk('Paris', 2, 0, 5), Chunk('Paris', 4, 0, 5))
    catalog.ingest_chunks(chunks, 'digest', source='guide', operation_key='import')
"""
    subprocess.run([sys.executable, "-c", indexer, dsn], timeout=30, check=True)
    with psycopg.connect(dsn) as db:
        catalog = PostgresCatalog(db)
        hits = catalog.retrieve("Paris").evidence
        assert [(e.position, e.page, e.start, e.end) for e in hits] == [(0, 2, 0, 5), (1, 4, 0, 5)]
        chunks = (Chunk("Paris", 2, 0, 5), Chunk("Paris", 4, 0, 5))
        receipt = catalog.receipt("import")
        assert receipt == catalog.ingest_chunks(
            chunks, "digest", source="guide", operation_key="import"
        )
        with pytest.raises(OperationConflictError):
            catalog.ingest_chunks(chunks, "changed", source="guide", operation_key="import")
        with pytest.raises(OperationConflictError):
            catalog.ingest_chunks(chunks[::-1], "digest", source="guide", operation_key="import")
        assert receipt and receipt.active_revision
        edit = catalog.update(
            receipt.document_id,
            source="new",
            expected_revision=receipt.active_revision,
            operation_key="rename",
        )
        assert [(e.source, e.page, e.revision) for e in catalog.retrieve("paris").evidence] == [
            ("new", 2, edit.active_revision),
            ("new", 4, edit.active_revision),
        ]
        assert catalog.receipt("missing") is None
        assert not catalog.retrieve("!?").evidence


@pytest.mark.parametrize("same_key", [True, False])
def test_fenced_competing_publications(dsn: str, same_key: bool) -> None:
    import psycopg

    with psycopg.connect(dsn) as first, psycopg.connect(dsn) as second:
        writer = PostgresCatalog(first, create=True)
        other = PostgresCatalog(second)
        initial = writer.ingest("Madrid", operation_key="start")
        assert initial.active_revision
        gate = Barrier(2)

        def replace(catalog: PostgresCatalog, city: str) -> WriteReceipt | None:
            gate.wait(10)
            try:
                return catalog.update(
                    initial.document_id,
                    city,
                    expected_revision=initial.active_revision,
                    operation_key=city,
                )
            except RevisionConflictError:
                return None

        with ThreadPoolExecutor(2) as pool:
            outcomes = list(
                pool.map(replace, [writer, other], ["Paris", "Paris" if same_key else "Rome"])
            )
        if same_key:
            assert outcomes[0] == outcomes[1] and outcomes[0]
        else:
            assert outcomes.count(None) == 1
        (hit,) = other.retrieve("Madrid Rome Paris").evidence
        assert hit.text in ("Paris", "Rome")
        assert hit.revision in {r.active_revision for r in outcomes if r}
        tombstone = other.delete(
            initial.document_id, expected_revision=hit.revision, operation_key="delete"
        )
        assert tombstone.active_revision is None
        assert writer.receipt("delete") == tombstone
        with pytest.raises(DocumentNotFoundError):
            writer.update(
                initial.document_id, "Berlin", expected_revision=hit.revision, operation_key="late"
            )
        assert writer.ingest("Madrid", operation_key="start") == initial
        assert not writer.retrieve("Madrid Rome Paris Berlin").evidence
        assert writer.receipt("late") is None


def test_verification_failure_rolls_back_all_rows(
    dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg

    with psycopg.connect(dsn) as db:
        catalog = PostgresCatalog(db, create=True)
        first = catalog.ingest("Paris", operation_key="insert")
        assert first.active_revision
        monkeypatch.setattr(postgres, "_index", lambda *args: None)
        with pytest.raises(CatalogError):
            catalog.update(
                first.document_id,
                "Berlin",
                expected_revision=first.active_revision,
                operation_key="lost",
            )
        assert catalog.receipt("lost") is None
        (hit,) = catalog.retrieve("Berlin Paris").evidence
        assert (hit.text, hit.revision) == ("Paris", first.active_revision)


def test_migration_detects_intervening_edit_and_fences_old_worker(
    dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg

    with psycopg.connect(dsn) as primary, psycopg.connect(dsn) as worker:
        admin = PostgresCatalog(primary, create=True)
        old = PostgresCatalog(worker)
        admin.ingest("café", operation_key="old")
        original = postgres._index

        def write_during_backfill(*args: Any) -> None:
            original(*args)
            assert not old.retrieve("cafe").evidence
            old.ingest("tête", operation_key="new")

        with monkeypatch.context() as patch:
            # Only the migration connection stages an index under the injected edit.
            def backfill(db: Any, *args: Any) -> None:
                if db is primary:
                    write_during_backfill(db, *args)
                else:
                    original(db, *args)

            patch.setattr(postgres, "_index", backfill)
            with pytest.raises(RevisionConflictError):
                admin.migrate("accentfold-v1")
        assert not old.retrieve("cafe tete").evidence
        admin.migrate("accentfold-v1")
        with pytest.raises(RevisionConflictError):
            old.ingest("stale", operation_key="stale")
        latest = PostgresCatalog(primary)
        assert latest.receipt("stale") is None
        assert {e.text for e in latest.retrieve("cafe tete").evidence} == {"café", "tête"}
        latest.migrate("casefold-v1")
        with pytest.raises(RevisionConflictError):
            old.retrieve("café")
        assert not PostgresCatalog(worker).retrieve("cafe tete").evidence


def test_restore_verifies_index_and_rotates_identity(
    dsn: str, cluster: str, tmp_path: Path
) -> None:
    import psycopg
    from pgserver._commands import POSTGRES_BIN_PATH

    with psycopg.connect(dsn) as connection:
        first = PostgresCatalog(connection, create=True)
        receipt = first.ingest("Oslo", operation_key="create")
    dump = tmp_path / "backup.sql"
    subprocess.run(
        [POSTGRES_BIN_PATH / "pg_dump", "--dbname", dsn, "--schema=nexrag_catalog", "--file", dump],
        check=True,
        timeout=30,
    )
    restored = _database(cluster)
    subprocess.run(
        [
            POSTGRES_BIN_PATH / "psql",
            "-X",
            "--dbname",
            restored,
            "-v",
            "ON_ERROR_STOP=1",
            "-f",
            dump,
        ],
        check=True,
        timeout=30,
    )
    with psycopg.connect(restored, autocommit=True) as db:
        old = PostgresCatalog(db)
        old.adopt_restored()
        with pytest.raises(CapabilityError):
            old.retrieve("Oslo")
        reopened = PostgresCatalog(db)
        assert reopened.receipt("create") == receipt
        assert reopened.retrieve("Oslo").evidence[0].revision == receipt.active_revision
        db.execute("DELETE FROM nexrag_catalog.postings")
        with pytest.raises(CatalogError):
            reopened.adopt_restored()


def test_connection_ownership_and_schema_fencing(dsn: str) -> None:
    import psycopg

    with psycopg.connect(dsn) as db:
        with pytest.raises(CatalogError):
            PostgresCatalog(db)
        client = PostgresCatalog(db, create=True)
        db.execute("SELECT 1")
        with pytest.raises(CapabilityError):
            client.ingest("private", operation_key="x")
        assert db.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
        db.rollback()
        assert client.receipt("x") is None
        assert not db.closed
        db.execute("UPDATE nexrag_catalog.meta SET version=999")
        db.commit()
        with pytest.raises(CapabilityError):
            client.ingest("secret", operation_key="bad")
        with pytest.raises(CapabilityError):
            PostgresCatalog(db)


def test_async_cancellation_drains_before_returning_borrowed_connection(
    dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg

    arrived = Event()
    release = Event()
    original = postgres._index

    def pause(*args: Any) -> None:
        arrived.set()
        assert release.wait(timeout=10)
        original(*args)

    monkeypatch.setattr(postgres, "_index", pause)

    async def run(db: Any) -> None:
        client = await PostgresCatalog.run_async(PostgresCatalog, db, create=True)
        pending = asyncio.create_task(
            client.run_async(client.ingest, "Oslo", operation_key="create")
        )
        try:
            assert await asyncio.to_thread(arrived.wait, 10)
            pending.cancel()
            await asyncio.sleep(0)
            assert not pending.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert not db.closed and db.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
        assert await client.run_async(client.receipt, "create") is not None

    with psycopg.connect(dsn) as db:
        asyncio.run(run(db))


def test_invalid_inputs_refused_before_publication(dsn: str) -> None:
    import psycopg

    from nexrag.v1 import CapacityError

    with psycopg.connect(dsn, row_factory=psycopg.rows.dict_row) as custom:
        with pytest.raises(CapabilityError):
            PostgresCatalog(custom)
    with psycopg.connect(dsn) as db:
        client = PostgresCatalog(db, create=True)
        for invalid in ("\x00", "\ud800", "  "):
            with pytest.raises(ValueError):
                client.ingest(invalid, operation_key="key")
        with pytest.raises(ValueError):
            client.ingest_chunks(
                (Chunk("Paris", 1, 0, 6),), "one", source="guide", operation_key="key"
            )
        with pytest.raises(CapacityError):
            client.ingest_chunks((), "one", source="guide", operation_key="key")
        with pytest.raises(CapacityError):
            client.ingest("a\n\n" * 1025, operation_key="key")
        with pytest.raises(ValueError):
            client.update("doc", expected_revision="v", operation_key="key")
        with pytest.raises(ValueError):
            client.retrieve("Paris", top_k=True)
        with pytest.raises(ValueError):
            client.migrate("unknown")
        assert client.receipt("key") is None
        client.ingest("Paris", source="guide", operation_key="key")
        with pytest.raises(OperationConflictError):
            client.ingest_chunks(
                (Chunk("Paris", None, 0, 5),), "Paris", source="guide", operation_key="key"
            )
        db.execute("DELETE FROM nexrag_catalog.operations")
        db.commit()
        with pytest.raises(CatalogError):
            client.adopt_restored()
