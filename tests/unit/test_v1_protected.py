"""Protected SQLite operations through the public sync and async clients."""

import asyncio
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from nexrag.v1 import (
    AsyncNexRAG,
    CapabilityError,
    DocumentNotFoundError,
    NexRAG,
    Page,
    ParseLimits,
    RetrievalResult,
    RevisionConflictError,
    TextSource,
    WriteReceipt,
    _catalog,
)
from nexrag.v1.access import AccessDeniedError, Action, Grant, Scope
from nexrag.v1.state import (
    CurrentScope,
    EvidenceCache,
    ScopeChangedError,
    ScopeKey,
    SessionStore,
)

EDITOR = Scope("rail", "guides", "editor")
READER = Scope("rail", "guides", "reader")
OTHER_TENANT = Scope("tram", "guides", "editor")
OTHER_COLLECTION = Scope("rail", "timetables", "editor")
_DENIED = (AccessDeniedError, ScopeChangedError)


class Authority:
    """Mutable host decisions shared by independent clients."""

    def __init__(self) -> None:
        self.rules: dict[tuple[Scope, Action], Grant | None] = {}

    def authorize(self, scope: Scope, action: Action) -> Grant:
        grant = self.rules.get((scope, action), Grant("initial"))
        if grant is None:
            raise AccessDeniedError()
        return grant


class CountingCache(EvidenceCache):
    def __init__(self) -> None:
        super().__init__()
        self.hits = 0

    def get(self, scope: ScopeKey, key: str, *, current: CurrentScope) -> RetrievalResult | None:
        result = super().get(scope, key, current=current)
        if result is not None:
            self.hits += 1
        return result


@pytest.mark.parametrize("other", [OTHER_TENANT, OTHER_COLLECTION])
def test_shared_catalog_separates_collections(tmp_path: Path, other: Scope) -> None:
    db = tmp_path / "many.sqlite"
    policy = Authority()
    cache = EvidenceCache()
    sessions = SessionStore()
    with (
        NexRAG(database=db, scope=EDITOR, policy=policy, cache=cache, sessions=sessions) as first,
        NexRAG(database=db, scope=other, policy=policy, cache=cache, sessions=sessions) as second,
    ):
        paris = first.ingest("Paris", operation_key="create")
        berlin = second.ingest("Berlin", operation_key="create")
        assert paris.document_id != berlin.document_id
        assert first.receipt("create") == paris
        assert second.receipt("create") == berlin
        old = first.retrieve("Paris Berlin")
        first.remember("chat", "Which city?", old, expected_version=0)
        assert not second.history("chat").turns
        assert [hit.text for hit in second.retrieve("Paris Berlin").evidence] == ["Berlin"]
        assert [hit.text for hit in first.retrieve("Paris Berlin").evidence] == ["Paris"]
        with pytest.raises(_DENIED):
            second.remember("chat", "Wrong scope", old, expected_version=0)
        assert not second.history("chat").turns
        assert paris.active_revision
        with pytest.raises((AccessDeniedError, DocumentNotFoundError)):
            second.delete(
                paris.document_id,
                expected_revision=paris.active_revision,
                operation_key="remove",
            )
        assert not second.receipt("remove")
        assert first.retrieve("Paris").evidence == old.evidence


def test_principals_share_documents_but_not_receipts_or_sessions(tmp_path: Path) -> None:
    db = tmp_path / "principals.sqlite"
    policy = Authority()
    sessions = SessionStore()
    with (
        NexRAG(database=db, scope=EDITOR, policy=policy, sessions=sessions) as editor,
        NexRAG(database=db, scope=READER, policy=policy, sessions=sessions) as reader,
    ):
        write = editor.ingest("Paris", operation_key="create")
        assert reader.receipt("create") is None
        item = reader.ingest("Rome", operation_key="create")
        assert editor.receipt("create") == write
        assert reader.receipt("create") == item
        result = reader.retrieve("Paris")
        assert result.evidence[0].document_id == write.document_id
        session = reader.remember("chat", "City?", result, expected_version=0)
        assert reader.history("chat") == session
        assert not editor.history("chat").turns
        with pytest.raises(RevisionConflictError):
            reader.remember("chat", "Stale", result, expected_version=0)
        policy.rules[READER, "clear"] = None
        with pytest.raises(_DENIED):
            reader.clear_history("chat", expected_version=session.version)
        assert reader.history("chat") == session
        policy.rules[READER, "clear"] = Grant("no-targets", frozenset())
        with pytest.raises(_DENIED):
            reader.clear_history("chat", expected_version=session.version)
        assert reader.history("chat") == session
        del policy.rules[READER, "clear"]
        cleared = reader.clear_history("chat", expected_version=session.version)
        assert cleared.version != session.version
        assert not cleared.turns and reader.history("chat") == cleared
        with pytest.raises(RevisionConflictError):
            reader.clear_history("chat", expected_version=session.version)


@pytest.mark.parametrize("other", [OTHER_TENANT, OTHER_COLLECTION])
def test_dedicated_file_rejects_rebinding(tmp_path: Path, other: Scope) -> None:
    db = tmp_path / "one.sqlite"
    policy = Authority()
    with NexRAG(database=db, scope=EDITOR, policy=policy, dedicated=True) as owner:
        item = owner.ingest("Paris", operation_key="create")
    with NexRAG(database=db, scope=READER, policy=policy, dedicated=True) as reader:
        assert reader.retrieve("Paris").evidence[0].document_id == item.document_id
    with (
        pytest.raises(CapabilityError),
        NexRAG(database=db, scope=other, policy=policy, dedicated=True) as foreign,
    ):
        foreign.ingest("Rome", operation_key="create")
    with pytest.raises(CapabilityError), NexRAG(database=db) as public:
        public.retrieve("Paris")


def test_public_and_protected_catalogs_are_not_interchangeable(tmp_path: Path) -> None:
    public = tmp_path / "public.sqlite"
    protected = tmp_path / "protected.sqlite"
    policy = Authority()
    with NexRAG(database=public) as guest:
        guest.ingest("Oslo", operation_key="create")
    with (
        pytest.raises(CapabilityError),
        NexRAG(database=public, scope=EDITOR, policy=policy) as bad,
    ):
        bad.retrieve("Oslo")
    with NexRAG(database=protected, scope=EDITOR, policy=policy) as owner:
        owner.ingest("Paris", operation_key="create")
    with pytest.raises(CapabilityError), NexRAG(database=protected) as bad:
        bad.ingest("Oslo", operation_key="create")


def test_authorization_precedes_parsing_and_replay(tmp_path: Path) -> None:
    class Unreachable:
        def parse(self, data: bytes, *, source: str, limits: ParseLimits) -> list[Page]:
            pytest.fail("A denied input was sent to a parser.")

    policy = Authority()
    with NexRAG(database=tmp_path / "auth.db", scope=EDITOR, policy=policy) as client:
        original = client.ingest("Paris", operation_key="create")
        assert original.active_revision
        policy.rules[EDITOR, "ingest"] = None
        with pytest.raises(AccessDeniedError):
            client.ingest("Paris", operation_key="create")
        with pytest.raises(AccessDeniedError):
            client.ingest_source(
                TextSource("private", "guide"), parser=Unreachable(), operation_key="new"
            )
        assert client.receipt("new") is None
        restricted = Grant("other-docs", frozenset({"other"}))
        policy.rules[EDITOR, "receipt"] = restricted
        with pytest.raises(AccessDeniedError):
            client.receipt("create")
        policy.rules[EDITOR, "update"] = restricted
        policy.rules[EDITOR, "delete"] = restricted
        with pytest.raises(AccessDeniedError):
            client.update(
                original.document_id,
                "Rome",
                expected_revision=original.active_revision,
                operation_key="edit",
            )
        with pytest.raises(AccessDeniedError):
            client.delete(
                original.document_id,
                expected_revision=original.active_revision,
                operation_key="remove",
            )
        assert client.retrieve("Paris").evidence[0].revision == original.active_revision


def test_disallowed_rows_cannot_change_scores_or_consume_top_k(tmp_path: Path) -> None:
    policy = Authority()
    db = tmp_path / "rank.db"
    with (
        NexRAG(database=db, scope=EDITOR, policy=policy) as editor,
        NexRAG(database=db, scope=READER, policy=policy) as reader,
    ):
        a = editor.ingest("Paris travel", operation_key="a")
        b = editor.ingest("Berlin travel", operation_key="b")
        policy.rules[READER, "retrieve"] = Grant("two", frozenset({a.document_id, b.document_id}))
        baseline = reader.retrieve("Paris Berlin").evidence
        assert len(baseline) == 2
        editor.ingest("Paris Berlin\n\n" + "Paris\n\n" * 20, operation_key="hidden")
        assert reader.retrieve("Paris Berlin").evidence == baseline
        assert reader.retrieve("Paris Berlin", top_k=1).evidence == baseline[:1]
        policy.rules[READER, "retrieve"] = Grant("none", frozenset())
        assert not reader.retrieve("Paris Berlin").evidence


def test_cache_and_history_reauthorize_on_revocation(tmp_path: Path) -> None:
    db = tmp_path / "revoked.db"
    policy = Authority()
    cache = CountingCache()
    sessions = SessionStore()
    with (
        NexRAG(database=db, scope=EDITOR, policy=policy, cache=cache, sessions=sessions) as editor,
        NexRAG(database=db, scope=READER, policy=policy, cache=cache, sessions=sessions) as reader,
    ):
        public = editor.ingest("Paris rail", operation_key="one")
        editor.ingest("Berlin rail", operation_key="two")
        old = reader.retrieve("rail")
        assert len(old.evidence) == 2
        warm = reader.retrieve("rail")
        assert warm.evidence == old.evidence and warm.trace_id != old.trace_id
        assert cache.hits == 1
        assert len(reader.retrieve("rail", top_k=1).evidence) == 1
        reader.remember("chat", "Where?", old, expected_version=0)
        assert reader.history("chat").turns
        policy.rules[READER, "retrieve"] = Grant("narrower", frozenset({public.document_id}))
        assert [e.text for e in reader.retrieve("rail").evidence] == ["Paris rail"]
        assert not reader.history("chat").turns
        with pytest.raises(_DENIED):
            reader.remember("chat", "Outdated", old, expected_version=0)
        policy.rules[READER, "retrieve"] = None
        with pytest.raises(_DENIED):
            reader.retrieve("rail")
        assert editor.retrieve("rail").evidence == old.evidence


def test_history_cannot_import_modified_evidence(tmp_path: Path) -> None:
    policy = Authority()
    with NexRAG(
        database=tmp_path / "turn.db", scope=EDITOR, policy=policy, sessions=SessionStore()
    ) as app:
        app.ingest("Paris", operation_key="one")
        result = app.retrieve("Paris")
        altered = replace(result, evidence=(replace(result.evidence[0], text="unverified"),))
        with pytest.raises(_DENIED):
            app.remember("chat", "Where?", altered, expected_version=0)
        assert not app.history("chat").turns
        policy.rules[EDITOR, "session"] = None
        with pytest.raises(_DENIED):
            app.remember("chat", "Where?", result, expected_version=0)
        with pytest.raises(_DENIED):
            app.history("chat")


def test_async_publication_invalidates_cached_evidence_and_turns(tmp_path: Path) -> None:
    async def run() -> None:
        db = tmp_path / "async.db"
        policy = Authority()
        cache = CountingCache()
        sessions = SessionStore()
        async with (
            AsyncNexRAG(database=db, scope=EDITOR, policy=policy) as writer,
            AsyncNexRAG(
                database=db, scope=READER, policy=policy, cache=cache, sessions=sessions
            ) as reader,
        ):
            old = await writer.ingest("Paris", operation_key="create")
            assert old.active_revision
            assert await writer.receipt("create") == old
            initial = await reader.retrieve("Paris Berlin")
            assert initial.evidence[0].text == "Paris"
            assert (await reader.retrieve("Paris Berlin")).evidence == initial.evidence
            assert cache.hits == 1
            saved = await reader.remember("same", "Where?", initial, expected_version=0)
            assert await reader.history("same") == saved
            changed = await writer.update(
                old.document_id,
                "Berlin",
                expected_revision=old.active_revision,
                operation_key="edit",
            )
            assert changed.active_revision
            current = await reader.retrieve("Paris Berlin")
            assert [hit.text for hit in current.evidence] == ["Berlin"]
            assert not (await reader.history("same")).turns
            with pytest.raises(_DENIED):
                await reader.remember("same", "Stale", initial, expected_version=0)
            valid = await reader.remember("same", "Where?", current, expected_version=0)
            cleared = await reader.clear_history("same", expected_version=valid.version)
            assert cleared.version != valid.version and not cleared.turns
            await reader.remember("same", "Current", current, expected_version=cleared.version)
            await writer.delete(
                old.document_id, expected_revision=changed.active_revision, operation_key="delete"
            )
            assert not (await reader.retrieve("Paris Berlin")).evidence
            assert not (await reader.history("same")).turns

    asyncio.run(run())


def test_revoked_during_extraction_cannot_publish(tmp_path: Path) -> None:
    policy = Authority()

    class PausingParser:
        def parse(self, data: bytes, *, source: str, limits: ParseLimits) -> list[Page]:
            policy.rules[EDITOR, "ingest"] = None
            return [Page(data.decode())]

    with NexRAG(database=tmp_path / "extract.db", scope=EDITOR, policy=policy) as client:
        client.ingest("Oslo", operation_key="seed")
        with pytest.raises(_DENIED):
            client.ingest_source(
                TextSource("Paris", "guide"), parser=PausingParser(), operation_key="new"
            )
        assert client.receipt("new") is None
        assert not client.retrieve("Paris").evidence


def test_cached_disclosure_stops_on_late_revocation(tmp_path: Path) -> None:
    class RevokingAuthority(Authority):
        revoke_after_admission = False

        def authorize(self, scope: Scope, action: Action) -> Grant:
            grant = super().authorize(scope, action)
            if self.revoke_after_admission and action == "retrieve":
                self.rules[scope, action] = None
            return grant

    policy = RevokingAuthority()
    cache = CountingCache()
    with NexRAG(database=tmp_path / "late.db", scope=EDITOR, policy=policy, cache=cache) as app:
        app.ingest("Paris", operation_key="create")
        assert app.retrieve("Paris").evidence
        assert app.retrieve("Paris").evidence and cache.hits == 1
        policy.revoke_after_admission = True
        with pytest.raises(_DENIED):
            app.retrieve("Paris")


def test_same_scope_and_epoch_in_different_files_do_not_share_results(tmp_path: Path) -> None:
    policy = Authority()
    cache = CountingCache()
    sessions = SessionStore()
    with (
        NexRAG(
            database=tmp_path / "a.db", scope=EDITOR, policy=policy, cache=cache, sessions=sessions
        ) as a,
        NexRAG(
            database=tmp_path / "b.db", scope=EDITOR, policy=policy, cache=cache, sessions=sessions
        ) as b,
    ):
        a.ingest("Paris", operation_key="one")
        b.ingest("Rome", operation_key="one")
        old = a.retrieve("Paris Rome")
        a.remember("chat", "Where?", old, expected_version=0)
        assert [hit.text for hit in b.retrieve("Paris Rome").evidence] == ["Rome"]
        assert not b.history("chat").turns and cache.hits == 0


def test_incomplete_scope_bindings_cannot_open_public_storage(tmp_path: Path) -> None:
    db = tmp_path / "misconfigured.db"
    with (
        pytest.raises((ValueError, CapabilityError, AccessDeniedError)),
        NexRAG(database=db, scope=EDITOR) as no_policy,
    ):
        no_policy.ingest("Paris", operation_key="create")
    with (
        pytest.raises((ValueError, CapabilityError, AccessDeniedError)),
        NexRAG(database=db, policy=Authority()) as unscoped,
    ):
        unscoped.ingest("Paris", operation_key="create")
    assert not db.exists()


def test_session_grant_must_cover_every_contributing_document(tmp_path: Path) -> None:
    policy = Authority()
    with NexRAG(
        database=tmp_path / "history.db", scope=EDITOR, policy=policy, sessions=SessionStore()
    ) as client:
        allowed = client.ingest("Paris", operation_key="one")
        client.ingest("Rome", operation_key="two")
        policy.rules[EDITOR, "session"] = Grant("limited", frozenset({allowed.document_id}))
        both = client.retrieve("Paris Rome")
        assert len(both.evidence) == 2
        with pytest.raises(_DENIED):
            client.remember("chat", "Cities?", both, expected_version=0)
        assert not client.history("chat").turns
        paris = client.retrieve("Paris")
        saved = client.remember("chat", "City?", paris, expected_version=0)
        assert client.history("chat") == saved
        policy.rules[EDITOR, "session"] = Grant("revoked", frozenset())
        assert not client.history("chat").turns


def test_replay_rechecks_authority_after_receipt_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = Authority()
    lookup = _catalog._receipt

    def revoke(
        db: sqlite3.Connection, key: str, fingerprint: bytes | None = None
    ) -> WriteReceipt | None:
        existing = lookup(db, key, fingerprint)
        if existing is not None:
            policy.rules[EDITOR, "ingest"] = None
        return existing

    with NexRAG(database=tmp_path / "replay.db", scope=EDITOR, policy=policy) as app:
        original = app.ingest("Paris", operation_key="create")
        monkeypatch.setattr(_catalog, "_receipt", revoke)
        with pytest.raises(_DENIED):
            app.ingest("Paris", operation_key="create")
        assert app.receipt("create") == original


def test_denied_requests_never_probe_missing_catalog(tmp_path: Path) -> None:
    db = tmp_path / "missing.db"
    policy = Authority()
    for action in ("retrieve", "ingest", "receipt", "delete", "update", "session", "clear"):
        policy.rules[EDITOR, action] = None
    with NexRAG(database=db, scope=EDITOR, policy=policy, sessions=SessionStore()) as client:
        with pytest.raises(AccessDeniedError):
            client.retrieve("Paris")
        with pytest.raises(AccessDeniedError):
            client.receipt("unknown")
        with pytest.raises(AccessDeniedError):
            client.update("document", "Paris", expected_revision="r1", operation_key="edit")
        with pytest.raises(AccessDeniedError):
            client.delete("document", expected_revision="r1", operation_key="remove")
        with pytest.raises(AccessDeniedError):
            client.history("chat")
        with pytest.raises(AccessDeniedError):
            client.clear_history("chat", expected_version=0)
        with pytest.raises(AccessDeniedError):
            client.ingest("Paris", operation_key="new")
    assert not db.exists()


def test_stale_cache_backend_cannot_disclose_an_old_revision(tmp_path: Path) -> None:
    class StaleCache(EvidenceCache):
        def get(self, scope: ScopeKey, key: str, *, current: CurrentScope) -> RetrievalResult:
            return obsolete

    db = tmp_path / "stale.db"
    policy = Authority()
    with NexRAG(database=db, scope=EDITOR, policy=policy) as writer:
        original = writer.ingest("Paris", operation_key="create")
        assert original.active_revision
        obsolete = writer.retrieve("Paris")
        writer.update(
            original.document_id,
            "Rome",
            expected_revision=original.active_revision,
            operation_key="edit",
        )
    with NexRAG(database=db, scope=READER, policy=policy, cache=StaleCache()) as reader:
        with pytest.raises(_DENIED):
            reader.retrieve("Paris")


def test_revocation_before_commit_rolls_back_head_epoch_and_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = Authority()

    def revoke(point: str) -> None:
        if point == "before_commit":
            policy.rules[EDITOR, "update"] = None

    with NexRAG(
        database=tmp_path / "edit.db", scope=EDITOR, policy=policy, sessions=SessionStore()
    ) as app:
        original = app.ingest("Paris", operation_key="create")
        assert original.active_revision
        old = app.retrieve("Paris Rome")
        session = app.remember("chat", "Where?", old, expected_version=0)
        monkeypatch.setattr(_catalog, "_checkpoint", revoke)
        with pytest.raises(_DENIED):
            app.update(
                original.document_id,
                "Rome",
                expected_revision=original.active_revision,
                operation_key="edit",
            )
        assert app.receipt("edit") is None
        assert app.retrieve("Paris Rome").evidence == old.evidence
        assert app.history("chat") == session
