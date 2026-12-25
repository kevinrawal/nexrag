"""Durable single-host catalog contracts, including actual process interruption."""

import asyncio
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier, Event

import pytest

from nexrag.v1 import (
    AsyncNexRAG,
    CapabilityError,
    DocumentNotFoundError,
    NexRAG,
    OperationConflictError,
    RevisionConflictError,
    WriteReceipt,
    _catalog,
)


@pytest.fixture
def database(tmp_path: Path) -> Path:
    return tmp_path / "catalog.db"


def test_repeated_positions_and_metadata_survive_reopening(database: Path) -> None:
    with NexRAG(database=database) as writer:
        initial = writer.ingest("Paris\n\nRome\n\nParis", source="guide", operation_key="create")
        assert initial.active_revision
        duplicate = writer.ingest("Paris", source="guide", operation_key="duplicate")
        revised = writer.update(
            initial.document_id,
            source="atlas",
            expected_revision=initial.active_revision,
            operation_key="rename",
        )
        assert revised.document_id == initial.document_id
        assert revised.active_revision and revised.active_revision != initial.active_revision
        with pytest.raises(RevisionConflictError):
            writer.delete(
                initial.document_id,
                expected_revision=initial.active_revision,
                operation_key="stale",
            )

    with NexRAG(database=database) as reader:
        assert reader.receipt("create") == initial
        assert reader.receipt("rename") == revised
        assert reader.receipt("stale") is None
        hits = reader.retrieve("Paris Rome").evidence
        assert len(hits) == 4
        assert {
            (hit.document_id, hit.revision, hit.source, hit.position, hit.text) for hit in hits
        } == {
            (initial.document_id, revised.active_revision, "atlas", 0, "Paris"),
            (initial.document_id, revised.active_revision, "atlas", 1, "Rome"),
            (initial.document_id, revised.active_revision, "atlas", 2, "Paris"),
            (duplicate.document_id, duplicate.active_revision, "guide", 0, "Paris"),
        }


def test_replay_after_tombstone_never_resurrects_content(database: Path) -> None:
    with NexRAG(database=database) as rag:
        original = rag.ingest("Paris", operation_key="create")
        doc = original.document_id
        old = original.active_revision
        assert old
        revised = rag.update(doc, "Berlin", expected_revision=old, operation_key="replace")
        new = revised.active_revision
        assert new
        deletion = rag.delete(doc, expected_revision=new, operation_key="remove")
        assert deletion.active_revision is None

    with NexRAG(database=database) as rag:
        assert rag.receipt("remove") == deletion
        assert rag.ingest("Paris", operation_key="create") == original
        assert rag.update(doc, "Berlin", expected_revision=old, operation_key="replace") == revised
        assert rag.delete(doc, expected_revision=new, operation_key="remove") == deletion
        with pytest.raises(DocumentNotFoundError):
            rag.update(doc, "Rome", expected_revision=new, operation_key="late")
        assert rag.retrieve("Paris Berlin Rome").evidence == ()


def test_operation_key_binds_operation_target_and_input(database: Path) -> None:
    with NexRAG(database=database) as rag:
        first = rag.ingest("Paris", source="guide", operation_key="create")
        second = rag.ingest("Paris", source="guide", operation_key="other")
        assert first.active_revision and second.active_revision
        with pytest.raises(OperationConflictError):
            rag.ingest("Rome", source="guide", operation_key="create")
        with pytest.raises(OperationConflictError):
            rag.ingest("Paris", source="atlas", operation_key="create")
        with pytest.raises(OperationConflictError):
            rag.delete(
                first.document_id, expected_revision=first.active_revision, operation_key="create"
            )
        edit = rag.update(
            first.document_id, "Rome", expected_revision=first.active_revision, operation_key="edit"
        )
        assert edit.active_revision
        with pytest.raises(OperationConflictError):
            rag.update(
                second.document_id,
                "Rome",
                expected_revision=second.active_revision,
                operation_key="edit",
            )
        with pytest.raises(OperationConflictError):
            rag.update(
                first.document_id,
                "Rome",
                expected_revision=edit.active_revision,
                operation_key="edit",
            )
        assert rag.receipt("edit") == edit
        assert rag.receipt("create") == first
        assert rag.retrieve("Paris").evidence[0].document_id == second.document_id


def test_durable_writes_require_valid_keys(database: Path) -> None:
    with NexRAG(database=database) as rag:
        with pytest.raises(ValueError):
            rag.ingest("Paris")
        for key in ("", "  ", "x" * 129, "\ud800"):
            with pytest.raises(ValueError):
                rag.ingest("Paris", operation_key=key)
            with pytest.raises(ValueError):
                rag.receipt(key)
        key = "é" * 128
        write = rag.ingest("Paris", operation_key=key)
        assert rag.receipt(key) == write
        assert write.active_revision
        with pytest.raises(ValueError):
            rag.update(write.document_id, "Rome", expected_revision=write.active_revision)
        with pytest.raises(ValueError):
            rag.delete(write.document_id, expected_revision=write.active_revision)
        with pytest.raises(ValueError):
            rag.update(
                write.document_id, expected_revision=write.active_revision, operation_key="empty"
            )
        assert rag.receipt("empty") is None
        (only,) = rag.retrieve("Paris Rome").evidence
        assert only.revision == write.active_revision


def test_ephemeral_client_rejects_durability_options() -> None:
    with NexRAG() as rag:
        with pytest.raises(CapabilityError):
            rag.ingest("Paris", operation_key="create")
        with pytest.raises(CapabilityError):
            rag.receipt("create")
        write = rag.ingest("Paris")
        assert write.active_revision
        with pytest.raises(CapabilityError):
            rag.update(write.document_id, source="atlas", expected_revision=write.active_revision)


@pytest.mark.parametrize("stage", ["staged", "before_commit"])
def test_two_readers_see_unchanged_ranks_until_commit(
    database: Path, stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = Event(), Event()

    def pause(name: str) -> None:
        if name == stage:
            entered.set()
            assert release.wait(timeout=15), "writer was not released"

    with (
        NexRAG(database=database) as writer,
        NexRAG(database=database) as first,
        NexRAG(database=database) as second,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        writer.ingest("Paris", operation_key="a")
        writer.ingest("Berlin", operation_key="b")
        old = writer.ingest("Oslo", operation_key="c")
        assert old.active_revision
        baseline = first.retrieve("Paris Berlin").evidence
        assert len(baseline) == 2
        assert second.retrieve("Paris Berlin").evidence == baseline
        monkeypatch.setattr(_catalog, "_checkpoint", pause)
        future = pool.submit(
            writer.update,
            old.document_id,
            "Paris\n\nParis\n\nParis\n\nParis",
            expected_revision=old.active_revision,
            operation_key="replace",
        )
        try:
            assert entered.wait(timeout=10), f"writer never reached {stage}"
            for reader in (first, second):
                assert reader.retrieve("Paris Berlin").evidence == baseline
                assert reader.retrieve("Oslo").evidence[0].revision == old.active_revision
                assert reader.receipt("replace") is None
        finally:
            release.set()
        replacement = future.result(timeout=10)
        for reader in (first, second):
            assert reader.receipt("replace") == replacement
            assert reader.retrieve("Oslo").evidence == ()
            hits = reader.retrieve("Paris").evidence
            assert len(hits) == 5
            assert sum(h.revision == replacement.active_revision for h in hits) == 4


@pytest.mark.parametrize("same_request", [True, False], ids=["retry", "competing-revisions"])
def test_two_clients_race_one_revision(database: Path, same_request: bool) -> None:
    start = Barrier(2, timeout=10)
    with NexRAG(database=database) as seed:
        old = seed.ingest("Oslo", operation_key="create")

    def replace(city: str) -> WriteReceipt | None:
        assert old.active_revision
        with NexRAG(database=database) as writer:
            assert writer.receipt("create") == old
            start.wait()
            try:
                return writer.update(
                    old.document_id, city, expected_revision=old.active_revision, operation_key=city
                )
            except RevisionConflictError:
                return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(replace, ["Paris", "Paris" if same_request else "Rome"]))
    if same_request:
        assert results[0] is not None and results[0] == results[1]
    else:
        assert results.count(None) == 1
    with NexRAG(database=database) as reader:
        (only,) = reader.retrieve("Oslo Paris Rome").evidence
        winner = reader.receipt(only.text)
        assert winner is not None and winner in results
        assert winner.active_revision == only.revision
        assert reader.receipt("Rome" if only.text == "Paris" else "Paris") is None


# os._exit deliberately bypasses exceptions, finally blocks and SQLite connection cleanup.
_INTERRUPTED_REPLACEMENT = """
import os
import sys
from pathlib import Path
from nexrag.v1 import NexRAG, _catalog

def interrupt(stage):
    if stage == sys.argv[2]:
        os._exit(73)

_catalog._checkpoint = interrupt
with NexRAG(database=Path(sys.argv[1])) as client:
    client.update(sys.argv[3], "Berlin", expected_revision=sys.argv[4], operation_key="edit")
"""


@pytest.mark.parametrize("stage", ["staged", "before_commit", "after_commit"])
def test_crash_recovery_resolves_unknown_commit(database: Path, stage: str) -> None:
    with NexRAG(database=database) as seed:
        old = seed.ingest("Paris", operation_key="create")
    assert old.active_revision
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            _INTERRUPTED_REPLACEMENT,
            str(database),
            stage,
            old.document_id,
            old.active_revision,
        ],
        timeout=30,
        capture_output=True,
        text=True,
        check=False,
    )
    assert child.returncode == 73, child.stderr
    with NexRAG(database=database) as reader:
        receipt = reader.receipt("edit")
        (before_retry,) = reader.retrieve("Paris Berlin").evidence
        if stage == "after_commit":
            assert receipt is not None
            assert (before_retry.text, before_retry.revision) == ("Berlin", receipt.active_revision)
        else:
            assert receipt is None
            assert (before_retry.text, before_retry.revision) == ("Paris", old.active_revision)
        retried = reader.update(
            old.document_id, "Berlin", expected_revision=old.active_revision, operation_key="edit"
        )
        if receipt is not None:
            assert retried == receipt
        assert reader.receipt("edit") == retried
        (updated,) = reader.retrieve("Paris Berlin").evidence
        assert (updated.text, updated.revision) == ("Berlin", retried.active_revision)


@pytest.mark.parametrize("kind", ["other-application", "corrupt"])
def test_incompatible_file_is_left_intact(database: Path, kind: str) -> None:
    if kind == "corrupt":
        database.write_bytes(b"this is not a SQLite file")
    else:
        with closing(sqlite3.connect(database)) as conn:
            conn.execute("CREATE TABLE records (label TEXT)")
            conn.execute("INSERT INTO records VALUES ('preserve me')")
            conn.commit()
    before = database.read_bytes()
    with pytest.raises(CapabilityError), NexRAG(database=database) as rag:
        rag.ingest("Paris", operation_key="create")
    assert database.read_bytes() == before


def test_migration_fences_a_previously_open_writer(database: Path) -> None:
    with NexRAG(database=database) as writer:
        old = writer.ingest("Paris", operation_key="create")
        assert old.active_revision
        with closing(sqlite3.connect(database)) as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            conn.execute("PRAGMA user_version=999")
            with pytest.raises(CapabilityError):
                writer.update(
                    old.document_id,
                    "Berlin",
                    expected_revision=old.active_revision,
                    operation_key="stale",
                )
            with pytest.raises(CapabilityError), NexRAG(database=database) as new_client:
                new_client.retrieve("Paris")
            assert conn.execute("PRAGMA user_version").fetchone() == (999,)
            conn.execute(f"PRAGMA user_version={version}")
    with NexRAG(database=database) as reader:
        assert reader.receipt("stale") is None
        (hit,) = reader.retrieve("Paris Berlin").evidence
        assert (hit.text, hit.revision) == ("Paris", old.active_revision)


def test_async_recovery_after_cancelling_admitted_write(
    database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = Event()

    async def run() -> None:
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def pause(name: str) -> None:
            if name == "before_commit":
                loop.call_soon_threadsafe(started.set)
                assert release.wait(timeout=15), "writer was never released"

        async with AsyncNexRAG(database=database) as writer:
            monkeypatch.setattr(_catalog, "_checkpoint", pause)
            pending = asyncio.create_task(writer.ingest("Paris", operation_key="create"))
            try:
                await asyncio.wait_for(started.wait(), timeout=10)
                pending.cancel()
                await asyncio.sleep(0)
                assert not pending.done()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await pending

        async with AsyncNexRAG(database=database) as reader:
            outcome = await reader.receipt("create")
            assert outcome is not None and outcome.active_revision
            assert await reader.ingest("Paris", operation_key="create") == outcome
            (hit,) = (await reader.retrieve("Paris")).evidence
            assert hit.revision == outcome.active_revision
            updated = await reader.update(
                outcome.document_id,
                source="city",
                expected_revision=hit.revision,
                operation_key="edit",
            )
            assert updated.active_revision
            await reader.delete(
                outcome.document_id,
                expected_revision=updated.active_revision,
                operation_key="remove",
            )
            assert not (await reader.retrieve("Paris")).evidence

    asyncio.run(run())


def test_unicode_search_preserves_original_text(database: Path) -> None:
    with NexRAG(database=database) as rag:
        rag.ingest("Straße\n\nİstanbul", operation_key="guide")
        for query, expected in (
            ("Straße", "Straße"),
            ("STRASSE", "Straße"),
            ("İstanbul", "İstanbul"),
        ):
            (match,) = rag.retrieve(query).evidence
            assert match.text == expected
        assert rag.retrieve("!?").evidence == ()
        with pytest.raises(ValueError):
            rag.ingest("\ud800", operation_key="malformed")
        assert rag.receipt("malformed") is None


def test_replaced_catalog_fences_old_clients(database: Path) -> None:
    other = database.with_name("replacement.db")
    with NexRAG(database=database) as old:
        old.ingest("Oslo", operation_key="create")
        with NexRAG(database=other) as fresh:
            other_receipt = fresh.ingest("Paris", operation_key="create")
        other.replace(database)
        with pytest.raises(CapabilityError):
            old.receipt("create")
        with pytest.raises(CapabilityError):
            old.ingest("Berlin", operation_key="stale")
    with NexRAG(database=database) as reopened:
        assert reopened.receipt("create") == other_receipt
        assert reopened.receipt("stale") is None
        (hit,) = reopened.retrieve("Oslo Berlin Paris").evidence
        assert hit.text == "Paris"
