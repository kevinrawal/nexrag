"""Independent offline acceptance tests for optional SQLite passage vectors."""

import asyncio
import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from nexrag import AsyncNexRAG, NexRAG, SQLiteVectorProfile
from nexrag.v1 import AccessDeniedError, CapabilityError, Grant, Scope, ScopeChangedError
from nexrag.v1._sqlite_vectors import SQLiteVectorStore
from nexrag.v1._vector_reuse import VectorStoreError
from nexrag.v1.access import Action
from nexrag.v1.hybrid import RankedResult, Strategy

QUERY = "station"
PROFILE = SQLiteVectorProfile(encoder_id="qualification/rail", revision="r1", dimensions=3)


class Encoder:
    revision = "r1"

    def __init__(self, hook: Callable[[str], None] | None = None) -> None:
        self.inputs: list[str] = []
        self.hook = hook

    def encode(self, text: str) -> tuple[float, ...]:
        self.inputs.append(text)
        if self.hook is not None:
            self.hook(text)
        if "station" in text:
            return (0.17, 0.39, -0.62)
        return (0.55, 0.12, 0.93)


def compare(actual: RankedResult, expected: RankedResult) -> None:
    assert actual.branch_ranks == expected.branch_ranks
    assert actual.requested == expected.requested
    assert actual.underfilled == expected.underfilled
    assert [replace(hit, score=0) for hit in actual.result.evidence] == [
        replace(hit, score=0) for hit in expected.result.evidence
    ]
    assert [hit.score for hit in actual.result.evidence] == pytest.approx(
        [hit.score for hit in expected.result.evidence], rel=1e-13, abs=1e-15
    )


def vector_rows(path: Path) -> int | None:
    with closing(sqlite3.connect(path)) as db:
        table = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'vector_cache_v1'"
        ).fetchone()
        return db.execute("SELECT count(*) FROM vector_cache_v1").fetchone()[0] if table else None


@pytest.mark.parametrize("strategy", ["dense", "hybrid"])
def test_sync_and_async_share_exact_order_and_persist_across_reopen(
    tmp_path: Path, strategy: Strategy
) -> None:
    path = tmp_path / "one.sqlite"
    other_path = tmp_path / "two.sqlite"
    with NexRAG(database=path) as default:
        a = default.ingest("station route A", source="guide", operation_key="a")
        b = default.ingest("station route B", source="guide", operation_key="b")
        c = default.ingest("depot route C", source="notes", operation_key="c")
        assert default.ingest("station route B", source="guide", operation_key="b") == b
        baseline = Encoder()
        expected = default.search_exact(QUERY, strategy=strategy, encoder=baseline)
        assert sorted(baseline.inputs) == [
            "depot route C",
            QUERY,
            "station route A",
            "station route B",
        ]
        assert {hit.document_id for hit in expected.result.evidence} == {
            a.document_id,
            b.document_id,
            c.document_id,
        }
        assert vector_rows(path) is None
    options = {"document_ids": frozenset({a.document_id, c.document_id}), "source": "guide"}
    with NexRAG(database=path, vector_profile=PROFILE) as configured:
        cold = Encoder()
        compare(configured.search_exact(QUERY, strategy=strategy, encoder=cold), expected)
        assert cold.inputs == baseline.inputs
        warm = Encoder()
        compare(configured.search_exact(QUERY, strategy=strategy, encoder=warm), expected)
        assert warm.inputs == [QUERY]
        filtered = Encoder()
        result = configured.search_exact(QUERY, strategy=strategy, encoder=filtered, **options)
        assert [hit.document_id for hit in result.result.evidence] == [a.document_id]
        assert filtered.inputs == [QUERY]
        assert vector_rows(path) == 3

    async def check() -> None:
        async with (
            AsyncNexRAG(database=path, vector_profile=PROFILE) as configured,
            AsyncNexRAG(database=path) as default,
            AsyncNexRAG(database=other_path, vector_profile=PROFILE) as unrelated,
        ):
            reopened = Encoder()
            compare(
                await configured.search_exact(QUERY, strategy=strategy, encoder=reopened), expected
            )
            assert reopened.inputs == [QUERY]
            uncached = Encoder()
            compare(
                await default.search_exact(QUERY, strategy=strategy, encoder=uncached), expected
            )
            assert uncached.inputs == baseline.inputs
            assert vector_rows(path) == 3
            empty = Encoder()
            assert not (
                await configured.search_exact(
                    QUERY, strategy=strategy, encoder=empty, source="missing"
                )
            ).result.evidence
            assert not empty.inputs
            for client in (configured, default):
                with pytest.raises(ValueError) as exc:
                    await client.search_exact(QUERY, strategy=strategy, top_k=0, encoder=warm)
                assert str(exc.value) == "top_k must be between 1 and 100."
            foreign = await unrelated.ingest("station route A", source="guide", operation_key="a")
            separate = Encoder()
            result = await unrelated.search_exact(QUERY, strategy=strategy, encoder=separate)
            assert [hit.document_id for hit in result.result.evidence] == [foreign.document_id]
            assert foreign.document_id != a.document_id
            assert set(separate.inputs) == {QUERY, "station route A"}
            assert vector_rows(other_path) == 1

    asyncio.run(check())


@pytest.mark.parametrize("strategy", ["dense", "hybrid"])
def test_stale_or_interrupted_work_never_publishes_and_deletion_stays_deleted(
    tmp_path: Path, strategy: Strategy
) -> None:
    path = tmp_path / "edits.sqlite"
    with (
        NexRAG(database=path, vector_profile=PROFILE) as configured,
        NexRAG(database=path) as writer,
    ):
        first = writer.ingest("station route A", operation_key="first")
        second = writer.ingest("station route B", operation_key="second")
        assert first.active_revision and second.active_revision

        def interrupted(text: str) -> None:
            if text == QUERY:
                raise InterruptedError("test encoder interruption")

        with pytest.raises(InterruptedError, match="test encoder interruption"):
            configured.search_exact(QUERY, strategy=strategy, encoder=Encoder(interrupted))
        assert vector_rows(path) == 0

        with ThreadPoolExecutor(max_workers=1) as edits:

            def update_during_encode(text: str) -> None:
                if text == QUERY:
                    edits.submit(
                        writer.update,
                        first.document_id,
                        "station new route A",
                        expected_revision=first.active_revision,
                        operation_key="edit",
                    ).result(timeout=5)

            with pytest.raises(ScopeChangedError):
                configured.search_exact(
                    QUERY, strategy=strategy, encoder=Encoder(update_during_encode)
                )
        assert vector_rows(path) == 0
        before_deletion = Encoder()
        result = configured.search_exact(QUERY, strategy=strategy, encoder=before_deletion)
        assert first.active_revision not in {hit.revision for hit in result.result.evidence}
        assert len(before_deletion.inputs) == 3
        winning = writer.receipt("edit")
        assert winning and winning.active_revision
        replacement = writer.update(
            first.document_id,
            "station second revision",
            expected_revision=winning.active_revision,
            operation_key="edit-again",
        )
        updated = Encoder()
        fresh_result = configured.search_exact(QUERY, strategy=strategy, encoder=updated)
        assert updated.inputs == ["station second revision", QUERY]
        compare(fresh_result, writer.search_exact(QUERY, strategy=strategy, encoder=Encoder()))
        assert any(
            hit.revision == replacement.active_revision for hit in fresh_result.result.evidence
        )
        writer.delete(
            second.document_id,
            expected_revision=second.active_revision,
            operation_key="delete",
        )
        after_deletion = Encoder()
        result = configured.search_exact(QUERY, strategy=strategy, encoder=after_deletion)
        assert [hit.document_id for hit in result.result.evidence] == [first.document_id]
        assert after_deletion.inputs == [QUERY]
        compare(result, writer.search_exact(QUERY, strategy=strategy, encoder=Encoder()))
        assert configured.purge_vectors() > 0
        assert vector_rows(path) == 0
        after_purge = Encoder()
        compare(configured.search_exact(QUERY, strategy=strategy, encoder=after_purge), result)
        assert after_purge.inputs == ["station second revision", QUERY]
        incompatible = Encoder()
        incompatible.revision = "r2"
        with pytest.raises(ValueError):
            configured.search_exact(QUERY, strategy=strategy, encoder=incompatible)
        assert not incompatible.inputs
        with NexRAG(database=path, vector_profile=replace(PROFILE, revision="r2")) as new_model:
            compare(new_model.search_exact(QUERY, strategy=strategy, encoder=incompatible), result)
            assert set(incompatible.inputs) == {QUERY, "station second revision"}


class Authority:
    def __init__(self) -> None:
        self.denied: set[Action] = set()

    def authorize(self, scope: Scope, action: Action) -> Grant:
        if action in self.denied:
            raise AccessDeniedError()
        return Grant("qualification")


def test_disclosure_and_protected_search_never_touch_vector_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    public = tmp_path / "public.sqlite"
    protected = tmp_path / "protected.sqlite"
    secret = "qualification-secret-485671"
    with NexRAG(database=public, vector_profile=PROFILE) as configured:
        configured.ingest(f"station {secret}", operation_key="create")
        configured.search_exact(QUERY, encoder=Encoder())
        assert vector_rows(public) == 1

    def unexpected_store_access(*args: object, **kwargs: object) -> None:
        pytest.fail("The bypass path reached the persisted vector store.")

    for method in ("lookup", "publish", "purge"):
        monkeypatch.setattr(SQLiteVectorStore, method, unexpected_store_access)

    with NexRAG(database=public) as default:
        uncached = Encoder()
        default.search_exact(QUERY, strategy="dense", encoder=uncached)
        assert uncached.inputs == [f"station {secret}", QUERY]
        assert vector_rows(public) == 1

    def redact(text: str, item: object) -> str:
        return text.replace(secret, "[redacted]")

    with NexRAG(database=public, vector_profile=PROFILE) as configured:
        encoder = Encoder()
        configured.search_exact(f"{QUERY} {secret}", encoder=encoder, embedding_policy=redact)
        assert encoder.inputs == ["station [redacted]", "station [redacted]"]
        assert vector_rows(public) == 1
        rejected = Encoder()
        with pytest.raises(AccessDeniedError) as exc:
            configured.search_exact(
                f"{QUERY} {secret}", encoder=rejected, embedding_policy=lambda *args: ""
            )
        assert not rejected.inputs and secret not in str(exc.value)
        lexical = Encoder()
        configured.search_exact(QUERY, strategy="lexical", encoder=lexical)
        assert not lexical.inputs

    scope = Scope("rail", "guides", "reader")
    authority = Authority()
    with pytest.raises(CapabilityError):
        NexRAG(database=protected, vector_profile=PROFILE, scope=scope, policy=authority)
    with NexRAG(database=protected, scope=scope, policy=authority) as client:
        client.ingest(f"station {secret}", operation_key="create")
        protected_encoder = Encoder()
        client.search_exact(f"{QUERY} {secret}", encoder=protected_encoder, embedding_policy=redact)
        assert protected_encoder.inputs == ["station [redacted]", "station [redacted]"]

        def revoke(text: str, item: object) -> str:
            authority.denied.add("retrieve")
            return redact(text, item)

        denied = Encoder()
        with pytest.raises((AccessDeniedError, ScopeChangedError)) as exc:
            client.search_exact(f"{QUERY} {secret}", encoder=denied, embedding_policy=revoke)
        assert not denied.inputs and secret not in str(exc.value)
        authority.denied = {"embed"}
        with pytest.raises(AccessDeniedError):
            client.search_exact(QUERY, encoder=denied, embedding_policy=redact)
        assert not denied.inputs
        assert vector_rows(protected) is None

    captured = capsys.readouterr()
    assert secret not in caplog.text + captured.out + captured.err


def test_incompatible_auxiliary_schema_is_fail_closed_and_default_search_survives(
    tmp_path: Path,
) -> None:
    path = tmp_path / "corrupt.sqlite"
    with NexRAG(database=path) as client:
        client.ingest("station route A", operation_key="create")
        expected = client.search_exact(QUERY, encoder=Encoder())
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE vector_cache_v1 (sentinel TEXT)")
        db.execute("INSERT INTO vector_cache_v1 VALUES ('preserve')")
    with (
        NexRAG(database=path, vector_profile=PROFILE) as opted_in,
        NexRAG(database=path) as default,
    ):
        with pytest.raises(VectorStoreError):
            opted_in.search_exact(QUERY, encoder=Encoder())
        compare(default.search_exact(QUERY, encoder=Encoder()), expected)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT sentinel FROM vector_cache_v1").fetchall() == [("preserve",)]


def test_requested_corrupt_vector_cannot_reach_encoder_and_purge_recovers(tmp_path: Path) -> None:
    path = tmp_path / "corrupt-vector.sqlite"
    with NexRAG(database=path, vector_profile=PROFILE) as client:
        client.ingest("station route A", operation_key="create")
        expected = client.search_exact(QUERY, encoder=Encoder())
        with sqlite3.connect(path) as db:
            db.execute("UPDATE vector_cache_v1 SET vector = ?", (b"bad payload",))
        unused = Encoder()
        with pytest.raises(VectorStoreError, match="Corrupt"):
            client.search_exact(QUERY, encoder=unused)
        assert not unused.inputs
        assert client.purge_vectors() == 1
        cold = Encoder()
        compare(client.search_exact(QUERY, encoder=cold), expected)
        assert set(cold.inputs) == {QUERY, "station route A"}
