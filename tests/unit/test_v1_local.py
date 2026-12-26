"""Sprint 1 contracts exercised through the public v1 clients."""

import asyncio
import socket
from pathlib import Path

import pytest

from nexrag.v1 import (
    AsyncNexRAG,
    CapabilityError,
    CapacityError,
    DocumentNotFoundError,
    EngineClosedError,
    NexRAG,
    RevisionConflictError,
)


def test_local_search_uses_literal_inputs_without_network_or_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    attempts = []

    def reject_network(*args, **kwargs):
        attempts.append(args)
        raise AssertionError("Local retrieval attempted a network operation")

    path = tmp_path / "manual.txt"
    path.write_text("unrequested", encoding="utf-8")
    url = "https://example.invalid/timetable"

    async def exercise() -> None:
        # Windows asyncio creates its loopback wakeup socket during loop startup.
        # Install the guard after startup, before any SDK use.
        monkeypatch.setattr(socket, "getaddrinfo", reject_network)
        monkeypatch.setattr(socket.socket, "connect", reject_network)
        monkeypatch.setattr(socket.socket, "connect_ex", reject_network)
        async with AsyncNexRAG() as rag:
            await rag.ingest(path.name)
            await rag.ingest(url)
            assert (await rag.retrieve("unrequested")).status == "insufficient_evidence"
            assert (await rag.retrieve("manual")).evidence[0].text == path.name
            assert (await rag.retrieve("timetable")).evidence[0].text == url
            with pytest.raises(CapabilityError):
                await rag.query("When does the train leave?")

    asyncio.run(exercise())
    assert not attempts
    assert list(tmp_path.rglob("*")) == [path]
    assert path.read_text(encoding="utf-8") == "unrequested"


def test_local_retrieval_preserves_provenance_and_refreshes_trace() -> None:
    with NexRAG() as rag:
        empty = rag.retrieve("train")
        assert empty.status == "insufficient_evidence"
        assert empty.evidence == ()

        text = "Die Straße zum Bahnhof."
        receipt = rag.ingest(text, source="Wegweiser")
        result = rag.retrieve("STRASSE")
        again = rag.retrieve("STRASSE")
        assert result.status == "ok"
        assert isinstance(result.evidence, tuple)
        assert result.evidence == again.evidence
        (hit,) = result.evidence
        assert hit.document_id == receipt.document_id
        assert hit.revision == receipt.active_revision
        assert hit.source == "Wegweiser"
        assert hit.text == text
        assert hit.position == 0
        assert hit.score == 1.0
        assert hit.text not in repr(result)
        assert hit.source not in repr(result)
        traces = {op.trace_id for op in (empty, receipt, result, again)}
        assert len(traces) == 4 and all(traces)


def test_duplicate_labels_and_content_have_independent_identities() -> None:
    with NexRAG() as rag:
        a = rag.ingest("Train times", source="manual")
        b = rag.ingest("Train times", source="manual")
        assert a.document_id != b.document_id
        hits = rag.retrieve("train").evidence
        assert len(hits) == 2
        assert {h.document_id for h in hits} == {a.document_id, b.document_id}
        assert a.active_revision
        rag.delete(a.document_id, expected_revision=a.active_revision)
        (remaining,) = rag.retrieve("train").evidence
        assert remaining.document_id == b.document_id


def test_limit_is_applied_after_ranking_and_ties_are_stable() -> None:
    with NexRAG() as rag:
        ties = [rag.ingest("rail") for _ in range(6)]
        best = rag.ingest("rail fares")
        query = "rail rail fares"
        all_hits = rag.retrieve(query, top_k=100).evidence
        assert [hit.document_id for hit in all_hits] == [best.document_id] + [
            receipt.document_id for receipt in ties
        ]
        assert [hit.score for hit in all_hits] == [1.0] + [0.5] * 6
        assert rag.retrieve(query).evidence == all_hits[:5]
        assert rag.retrieve(query, top_k=1).evidence == all_hits[:1]
        assert rag.retrieve("boat").evidence == ()


@pytest.mark.parametrize("limit", [-1, 0, 101, True, 1.5])
def test_invalid_limits_are_rejected(limit: int) -> None:
    with NexRAG() as rag, pytest.raises(ValueError):
        rag.retrieve("rail", top_k=limit)


def test_input_limits_reject_unusable_queries_and_labels() -> None:
    with NexRAG() as rag:
        for source in ("   ", "x" * 1_025):
            with pytest.raises(ValueError):
                rag.ingest("private", source=source)
        assert not rag.retrieve("private").evidence
        for query in (" ", "y" * 4_097):
            with pytest.raises(ValueError):
                rag.retrieve(query)


def test_storage_budget_is_reclaimed_after_update_and_delete() -> None:
    with NexRAG() as rag:
        text = "é" * 65_536
        receipts = [rag.ingest(text) for _ in range(16)]
        with pytest.raises(CapacityError):
            rag.ingest("x")
        first = receipts[0]
        assert first.active_revision
        updated = rag.update(first.document_id, "x", expected_revision=first.active_revision)
        assert updated.active_revision
        with pytest.raises(CapacityError):
            rag.ingest(text)
        rag.delete(updated.document_id, expected_revision=updated.active_revision)
        rag.ingest(text)


def test_conflicts_and_deletion_never_resurrect_old_evidence() -> None:
    with NexRAG() as rag:
        first = rag.ingest("Paris", source="guide")
        doc_id = first.document_id
        old = first.active_revision
        assert old
        assert rag.retrieve("Paris").evidence
        latest = rag.update(doc_id, "Berlin", expected_revision=old)
        new = latest.active_revision
        assert new and new != old
        assert latest.document_id == doc_id
        with pytest.raises(RevisionConflictError):
            rag.update(doc_id, "Rome", expected_revision=old)
        with pytest.raises(RevisionConflictError):
            rag.delete(doc_id, expected_revision=old)
        assert rag.retrieve("Paris").evidence == ()
        assert rag.retrieve("Rome").evidence == ()
        (hit,) = rag.retrieve("Berlin").evidence
        assert (hit.document_id, hit.revision, hit.source) == (doc_id, new, "guide")
        deleted = rag.delete(doc_id, expected_revision=new)
        assert deleted.document_id == doc_id
        assert deleted.active_revision is None
        with pytest.raises(DocumentNotFoundError):
            rag.update(doc_id, "Paris", expected_revision=new)
        assert rag.retrieve("Berlin").evidence == ()
        assert rag.retrieve("Paris").evidence == ()


@pytest.mark.parametrize(
    ("replacement", "error"),
    [("", ValueError), (" \n\t", ValueError), ("x" * 65_537, CapacityError)],
    ids=["empty", "whitespace", "over-capacity"],
)
def test_failed_write_preserves_active_revision(replacement: str, error: type[Exception]) -> None:
    with NexRAG() as rag:
        first = rag.ingest("Paris")
        assert first.active_revision
        before = rag.retrieve("Paris").evidence
        with pytest.raises(error):
            rag.update(first.document_id, replacement, expected_revision=first.active_revision)
        assert rag.retrieve("Paris").evidence == before
        rag.update(first.document_id, "Berlin", expected_revision=first.active_revision)


def test_instances_are_isolated_and_close_is_terminal() -> None:
    first = NexRAG()
    try:
        first.ingest("Copenhagen")
        with NexRAG() as second:
            assert second.retrieve("Copenhagen").evidence == ()
            second.ingest("Brussels")
        assert first.retrieve("Brussels").evidence == ()
        assert first.retrieve("Copenhagen").evidence
    finally:
        first.close()
    first.close()
    with pytest.raises(EngineClosedError):
        first.retrieve("Copenhagen")
    with pytest.raises(EngineClosedError):
        second.ingest("Paris")
    with NexRAG() as fresh:
        assert fresh.retrieve("Copenhagen").evidence == ()


def test_async_client_matches_sync_behavior() -> None:
    async def run() -> None:
        async with AsyncNexRAG() as rag:
            first = await rag.ingest("Straße", source="guide")
            old = first.active_revision
            assert old
            (hit,) = (await rag.retrieve("STRASSE", top_k=1)).evidence
            assert hit.revision == old
            latest = await rag.update(first.document_id, "Berlin", expected_revision=old)
            assert latest.active_revision and latest.active_revision != old
            assert (await rag.retrieve("Straße")).status == "insufficient_evidence"
            with pytest.raises(RevisionConflictError):
                await rag.delete(first.document_id, expected_revision=old)
            (hit,) = (await rag.retrieve("Berlin")).evidence
            assert (hit.source, hit.revision) == ("guide", latest.active_revision)
            with pytest.raises(CapabilityError):
                await rag.query("Berlin")
            await rag.delete(first.document_id, expected_revision=latest.active_revision)
            assert (await rag.retrieve("Berlin")).evidence == ()
        await rag.aclose()
        with pytest.raises(EngineClosedError):
            await rag.retrieve("Berlin")

    asyncio.run(run())


def test_two_threads_replacing_one_revision_have_one_winner() -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    with NexRAG() as rag, ThreadPoolExecutor(max_workers=2) as workers:
        first = rag.ingest("Old")
        barrier = Barrier(2, timeout=5)

        def replace(city: str) -> str | None:
            assert first.active_revision
            barrier.wait()
            try:
                rag.update(first.document_id, city, expected_revision=first.active_revision)
            except RevisionConflictError:
                return None
            return city

        results = list(workers.map(replace, ["Paris", "Berlin"]))
        assert results.count(None) == 1
        (hit,) = rag.retrieve("Old Paris Berlin").evidence
        assert hit.text in results


def test_clients_reject_wrong_loop() -> None:
    client = AsyncNexRAG()
    with asyncio.Runner() as owner, asyncio.Runner() as other:
        owner.run(client.ingest("Paris"))
        with pytest.raises(RuntimeError, match="loop"):
            other.run(client.retrieve("Paris"))
        owner.run(client.aclose())

    async def sync_misuse() -> None:
        with pytest.raises(RuntimeError, match="AsyncNexRAG"):
            NexRAG().retrieve("Paris")

    asyncio.run(sync_misuse())


def test_document_count_limit_allows_updates() -> None:
    async def run() -> None:
        async with AsyncNexRAG() as rag:
            for _ in range(1000):
                last = await rag.ingest("rail")
            with pytest.raises(CapacityError):
                await rag.ingest("bus")
            assert last.active_revision
            await rag.update(last.document_id, "bus", expected_revision=last.active_revision)
            assert (await rag.retrieve("bus")).evidence

    asyncio.run(run())


def test_async_local_operations_yield_to_pending_tasks() -> None:
    async def run() -> None:
        async with AsyncNexRAG() as rag:
            await rag.ingest("rail")
            heartbeat = asyncio.Event()
            asyncio.get_running_loop().call_soon(heartbeat.set)
            await rag.retrieve("rail")
            assert heartbeat.is_set()

    asyncio.run(run())


def test_oversized_identifiers_are_rejected_before_lookup() -> None:
    with NexRAG() as rag:
        with pytest.raises(ValueError, match="document_id"):
            rag.delete("x" * 129, expected_revision="old")
        with pytest.raises(ValueError, match="expected_revision"):
            rag.update("id", "example", expected_revision="x" * 129)
