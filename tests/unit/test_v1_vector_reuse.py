"""Exercise public catalog vector reuse through the SDK entry points."""

import asyncio
import sqlite3
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from nexrag import AsyncNexRAG, CapabilityError, NexRAG, SQLiteVectorProfile, VectorStoreError
from nexrag.v1 import AccessDeniedError, Action, Evidence, Grant, Scope, ScopeChangedError
from nexrag.v1._catalog import Catalog
from nexrag.v1._sqlite_vectors import SQLiteVectorStore
from nexrag.v1._vector_reuse import CatalogVersion, Vector, VectorKey
from nexrag.v1.hybrid import Strategy

PROFILE = SQLiteVectorProfile("test/fixture", "v1", 2)
QUERY = "signal"


class Encoder:
    revision = PROFILE.revision

    def __init__(self) -> None:
        self.calls: list[str] = []

    def encode(self, text: str) -> Vector:
        self.calls.append(text)
        return (0.12, 0.9) if text.startswith(QUERY) else (0.9, -0.12)


def has_store(db: Path) -> bool:
    with sqlite3.connect(db) as connection:
        return (
            connection.execute(
                "SELECT 1 FROM sqlite_schema WHERE name = 'vector_cache_v1'"
            ).fetchone()
            is not None
        )


@pytest.mark.parametrize("strategy", ["lexical", "dense", "hybrid"])
def test_sync_and_async_match_uncached_ranking(tmp_path: Path, strategy: Strategy) -> None:
    db = tmp_path / "public.sqlite"
    baseline, cold, warm = Encoder(), Encoder(), Encoder()
    with (
        NexRAG(database=db) as default,
        NexRAG(database=db, vector_profile=PROFILE) as managed,
    ):
        first = default.ingest("signal first", source="guide", operation_key="first")
        second = default.ingest("waypoint second", source="guide", operation_key="second")
        excluded = default.ingest("signal excluded", source="notes", operation_key="excluded")
        default.ingest("signal other", source="guide", operation_key="other")
        documents = frozenset({first.document_id, second.document_id, excluded.document_id})
        expected = default.search_exact(
            QUERY, strategy=strategy, encoder=baseline, document_ids=documents, source="guide"
        )
        assert not has_store(db)
        actual = managed.search_exact(
            QUERY, strategy=strategy, encoder=cold, document_ids=documents, source="guide"
        )
        assert actual.result.evidence == expected.result.evidence
        assert actual.branch_ranks == expected.branch_ranks
        assert actual.requested == expected.requested
        assert cold.calls == baseline.calls
        assert sorted(cold.calls) == (
            [] if strategy == "lexical" else [QUERY, "signal first", "waypoint second"]
        )

    async def run() -> None:
        async with AsyncNexRAG(database=db, vector_profile=PROFILE) as client:
            result = await client.search_exact(
                QUERY, strategy=strategy, encoder=warm, document_ids=documents, source="guide"
            )
            assert result.result.evidence == expected.result.evidence
            assert result.branch_ranks == expected.branch_ranks
            assert result.requested == expected.requested
            assert warm.calls == ([] if strategy == "lexical" else [QUERY])
            assert has_store(db) == (strategy != "lexical")
            assert await client.purge_vectors() == (0 if strategy == "lexical" else 2)

    asyncio.run(run())


def test_eligibility_and_lazy_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "public.sqlite"
    encoder = Encoder()

    def approve(text: str, item: Evidence | None) -> str:
        return f"{text} approved"

    def deny(text: str, item: Evidence | None) -> None:
        return None

    def unexpected_store(self: Catalog) -> SQLiteVectorStore:
        raise AssertionError("Ineligible searches must bypass the store")

    # An empty eligible search needs no storage operation, including schema creation.
    with NexRAG(database=db, vector_profile=PROFILE) as client:
        client.ingest("signal first", operation_key="first")
        result = client.search_exact(QUERY, encoder=encoder, document_ids=frozenset())
        assert not result.result.evidence
        assert not encoder.calls
        assert not has_store(db)

        monkeypatch.setattr(Catalog, "_vector_store", unexpected_store)
        client.search_exact(QUERY, encoder=encoder, embedding_policy=approve)
        assert encoder.calls == ["signal first approved", "signal approved"]
        client.search_exact(QUERY, strategy="lexical", encoder=encoder)
        with pytest.raises(AccessDeniedError):
            client.search_exact(QUERY, encoder=encoder, embedding_policy=deny)
        assert encoder.calls == ["signal first approved", "signal approved"]
        assert not has_store(db)

    class Policy:
        def authorize(self, scope: Scope, action: Action) -> Grant:
            return Grant("v1")

    scope, policy = Scope("rail", "guide", "editor"), Policy()
    for client_type in (NexRAG, AsyncNexRAG):
        with pytest.raises(CapabilityError):
            client_type(vector_profile=PROFILE)
        with pytest.raises(CapabilityError):
            client_type(database=":memory:", vector_profile=PROFILE)
        with pytest.raises(CapabilityError):
            client_type(
                database=db,
                scope=scope,
                policy=policy,
                vector_profile=PROFILE,
            )
    with NexRAG(database=db) as unconfigured, pytest.raises(CapabilityError):
        unconfigured.purge_vectors()
    with NexRAG(database=tmp_path / "protected.sqlite", scope=scope, policy=policy) as protected:
        protected.ingest("signal protected", operation_key="protected")
        protected.search_exact(QUERY, encoder=encoder, embedding_policy=approve)


def test_profiles_are_isolated_and_purge_clears_all(tmp_path: Path) -> None:
    db = tmp_path / "public.sqlite"
    encoder = Encoder()
    with (
        NexRAG(database=db, vector_profile=PROFILE) as first,
        NexRAG(
            database=db, vector_profile=replace(PROFILE, input_transform_id="alternate")
        ) as second,
    ):
        first.ingest("signal first", operation_key="first")
        first.search_exact(QUERY, encoder=encoder)
        second.search_exact(QUERY, encoder=encoder)
        assert encoder.calls == ["signal first", QUERY, "signal first", QUERY]
        assert first.purge_vectors() == 2
        assert second.purge_vectors() == 0


@pytest.mark.parametrize("invalid_text", ["signal second", QUERY])
def test_encoder_error_does_not_publish_partial_batch(tmp_path: Path, invalid_text: str) -> None:
    class InvalidEncoder(Encoder):
        def encode(self, text: str) -> Vector:
            vector = super().encode(text)
            return (1.0,) if text == invalid_text else vector

    with NexRAG(database=tmp_path / "public.sqlite", vector_profile=PROFILE) as client:
        client.ingest("signal first", operation_key="first")
        client.ingest("signal second", operation_key="second")
        with pytest.raises(ValueError, match="dimensions"):
            client.search_exact(QUERY, encoder=InvalidEncoder())
        assert client.purge_vectors() == 0


def test_revision_mismatch_and_change_on_warm_search(tmp_path: Path) -> None:
    class ChangingEncoder(Encoder):
        def encode(self, text: str) -> Vector:
            self.revision = "v2"
            return super().encode(text)

    with NexRAG(database=tmp_path / "public.sqlite", vector_profile=PROFILE) as client:
        client.ingest("signal first", operation_key="first")
        client.search_exact(QUERY, encoder=Encoder())
        encoder = ChangingEncoder()
        with pytest.raises(ScopeChangedError, match="encoder changed"):
            client.search_exact(QUERY, encoder=encoder)
        assert encoder.calls == [QUERY]
        with pytest.raises(ValueError, match="encoder revision"):
            client.search_exact(QUERY, encoder=encoder, document_ids=frozenset())
        assert encoder.calls == [QUERY]


@pytest.mark.parametrize("change_after_publish", [False, True])
def test_version_checked_at_publication_and_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change_after_publish: bool
) -> None:
    database = tmp_path / "public.sqlite"
    publish = SQLiteVectorStore.publish
    with (
        NexRAG(database=database, vector_profile=PROFILE) as reader,
        NexRAG(database=database) as writer,
        ThreadPoolExecutor(max_workers=1) as workers,
    ):
        first = writer.ingest("signal first", operation_key="first")
        assert first.active_revision is not None

        def publish_with_delete(
            store: SQLiteVectorStore,
            version: CatalogVersion,
            entries: Mapping[VectorKey, Vector],
            *,
            max_entries: int,
        ) -> None:
            if change_after_publish:
                publish(store, version, entries, max_entries=max_entries)
            workers.submit(
                writer.delete,
                first.document_id,
                expected_revision=first.active_revision,
                operation_key="delete",
            ).result(timeout=10)
            if not change_after_publish:
                publish(store, version, entries, max_entries=max_entries)

        monkeypatch.setattr(SQLiteVectorStore, "publish", publish_with_delete)
        with pytest.raises(ScopeChangedError):
            reader.search_exact(QUERY, encoder=Encoder())
        empty = reader.search_exact(QUERY, encoder=Encoder())
        assert not empty.result.evidence
        assert reader.purge_vectors() == int(change_after_publish)


def test_incompatible_store_fails_opted_in_search_without_encoding(tmp_path: Path) -> None:
    db = tmp_path / "public.sqlite"
    encoder = Encoder()
    with NexRAG(database=db, vector_profile=PROFILE) as client:
        client.ingest("signal first", operation_key="first")
        with sqlite3.connect(db) as connection:
            connection.execute("CREATE TABLE vector_cache_v1 (unexpected TEXT)")
            connection.execute("INSERT INTO vector_cache_v1 VALUES ('preserve me')")
        with pytest.raises(VectorStoreError):
            client.search_exact(QUERY, encoder=encoder)
        with pytest.raises(VectorStoreError):
            client.purge_vectors()
        assert not encoder.calls

    with NexRAG(database=db) as default:
        assert default.search_exact(QUERY, encoder=encoder).result.evidence
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT * FROM vector_cache_v1").fetchall() == [("preserve me",)]
