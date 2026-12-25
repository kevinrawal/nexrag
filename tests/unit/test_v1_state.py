"""State isolation, disclosure fences, immutable snapshots and atomic history writes."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest

from nexrag.v1.contracts import (
    CapacityError,
    Evidence,
    RetrievalResult,
    RevisionConflictError,
)
from nexrag.v1.state import (
    EvidenceCache,
    ScopeChangedError,
    ScopeKey,
    Session,
    SessionStore,
    Turn,
)

_SCOPE = ScopeKey("db", "tenant", "guide", "alice", "p1", 17)
_HIT = Evidence("doc", "rev", "file", "restricted text", 0, 0.5, 1, 0, 15)
_RESULT = RetrievalResult((_HIT,), "trace")
_TURN = Turn("private question", (_HIT,), "private answer")


def current() -> ScopeKey:
    return _SCOPE


def denied() -> ScopeKey:
    raise PermissionError("sensitive policy payload")


def test_cached_snapshots_are_independent_and_have_fresh_traces() -> None:
    cache = EvidenceCache()
    incoming = replace(_HIT)
    assert cache.put(_SCOPE, "plan-1", RetrievalResult((incoming,), "request"), current=current)
    object.__setattr__(incoming, "text", "mutated")
    first = cache.get(_SCOPE, "plan-1", current=current)
    assert first and first.evidence == (_HIT,)
    object.__setattr__(first.evidence[0], "text", "modified by caller")
    second = cache.get(_SCOPE, "plan-1", current=current)
    assert second and second.evidence == (_HIT,)
    assert len({"request", first.trace_id, second.trace_id}) == 3
    assert cache.get(_SCOPE, "plan-2", current=current) is None
    assert "restricted text" not in repr(second)
    assert "private" not in repr(_TURN)


@pytest.mark.parametrize(
    "field", ["store", "tenant", "collection", "principal", "policy_version", "epoch"]
)
def test_every_scope_dimension_isolates_state(field: str) -> None:
    other = replace(_SCOPE, **{field: 18 if field == "epoch" else "different"})
    cache = EvidenceCache()
    history = SessionStore()
    cache.put(_SCOPE, "k", _RESULT, current=current)
    saved = history.append(_SCOPE, "chat", _TURN, expected_version=0, current=current)
    assert cache.get(other, "k", current=lambda: other) is None
    assert history.read(other, "chat", current=lambda: other) == Session()
    with pytest.raises(ScopeChangedError):
        cache.get(_SCOPE, "k", current=lambda: other)
    with pytest.raises(ScopeChangedError):
        history.read(_SCOPE, "chat", current=lambda: other)
    with pytest.raises(ScopeChangedError):
        history.clear(_SCOPE, "chat", expected_version=saved.version, current=lambda: other)
    cache.clear(other, current=lambda: other)
    assert cache.get(_SCOPE, "k", current=current)
    assert history.read(_SCOPE, "chat", current=current) == saved


def test_late_writer_and_revoked_delivery() -> None:
    cache = EvidenceCache()
    store = SessionStore()
    revised = replace(_SCOPE, epoch=18)
    for checks in [(_SCOPE, revised), (_SCOPE, _SCOPE, revised)]:
        with pytest.raises(ScopeChangedError):
            cache.put(_SCOPE, "q", _RESULT, current=iter(checks).__next__)
        assert cache.get(revised, "q", current=lambda: revised) is None
        assert cache.get(_SCOPE, "q", current=current) is None

    cache.put(_SCOPE, "q", _RESULT, current=current)
    store.append(_SCOPE, "chat", _TURN, expected_version=0, current=current)
    with pytest.raises(ScopeChangedError):
        cache.get(_SCOPE, "q", current=iter([_SCOPE, revised]).__next__)
    with pytest.raises(ScopeChangedError):
        store.read(_SCOPE, "chat", current=iter([_SCOPE, revised]).__next__)
    with pytest.raises(ScopeChangedError) as exc:
        cache.clear(_SCOPE, current=denied)
    assert "sensitive" not in str(exc.value)
    assert cache.get(_SCOPE, "q", current=current)
    cache.clear(_SCOPE, current=current)
    assert cache.get(_SCOPE, "q", current=current) is None


def test_expiry_lru_payload_and_entry_limits() -> None:
    now = 100.0
    cache = EvidenceCache(max_entries=2, ttl_seconds=3, clock=lambda: now)
    for key in ("one", "two"):
        assert cache.put(_SCOPE, key, _RESULT, current=current)
    now += 2
    assert cache.get(_SCOPE, "one", current=current)
    cache.put(_SCOPE, "three", _RESULT, current=current)
    assert cache.get(_SCOPE, "two", current=current) is None
    now += 1
    assert cache.get(_SCOPE, "one", current=current) is None
    assert cache.get(_SCOPE, "three", current=current)
    tiny = EvidenceCache(max_bytes=132)
    miss = RetrievalResult((), "no-results")
    for key in ("one", "two", "three"):
        assert tiny.put(_SCOPE, key, miss, current=current)
    assert tiny.get(_SCOPE, "one", current=current) is None
    assert not tiny.put(_SCOPE, "two", _RESULT, current=current)
    assert tiny.get(_SCOPE, "two", current=current).evidence == ()


def test_session_history_cas_clear_expiry_and_budget() -> None:
    now = 60.0
    store = SessionStore(clock=lambda: now, ttl_seconds=1, max_bytes=1024)
    first = store.append(_SCOPE, "chat", _TURN, expected_version=0, current=current)
    assert first.turns == (_TURN,)
    object.__setattr__(first.turns[0], "answer", "changed")
    assert store.read(_SCOPE, "chat", current=current).turns == (_TURN,)
    with pytest.raises(RevisionConflictError):
        store.append(_SCOPE, "chat", _TURN, expected_version=0, current=current)
    with pytest.raises(RevisionConflictError):
        store.clear(_SCOPE, "chat", expected_version=0, current=current)
    with pytest.raises(CapacityError):
        store.append(
            _SCOPE, "chat", Turn("🧪" * 500, ()), expected_version=first.version, current=current
        )
    assert store.read(_SCOPE, "chat", current=current).turns == (_TURN,)
    second = store.append(_SCOPE, "chat", _TURN, expected_version=first.version, current=current)
    assert second.turns == (_TURN, _TURN)
    empty = store.clear(_SCOPE, "chat", expected_version=second.version, current=current)
    assert empty.turns == () and empty.version != second.version
    assert store.read(_SCOPE, "chat", current=current) == empty
    now += 1
    assert store.read(_SCOPE, "chat", current=current) == Session()
    updated = store.append(_SCOPE, "chat", _TURN, expected_version=0, current=current)
    assert updated.version != first.version
    with pytest.raises(RevisionConflictError):
        store.clear(_SCOPE, "chat", expected_version=first.version, current=current)


def test_competing_appends_have_one_winner() -> None:
    store = SessionStore()
    ready = Barrier(2, timeout=3)

    def append() -> Session | None:
        calls = 0

        def synchronize() -> ScopeKey:
            nonlocal calls
            calls += 1
            if calls == 2:
                ready.wait()
            return _SCOPE

        try:
            return store.append(_SCOPE, "chat", _TURN, expected_version=0, current=synchronize)
        except RevisionConflictError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(append) for _ in range(2)]
        outcomes = [f.result(timeout=5) for f in futures]
    assert outcomes.count(None) == 1
    assert store.read(_SCOPE, "chat", current=current) in outcomes


@pytest.mark.parametrize(
    "options",
    [{"max_bytes": True}, {"max_entries": 0}, {"ttl_seconds": float("nan")}, {"ttl_seconds": -1}],
)
def test_state_requires_valid_limits(options: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        EvidenceCache(**options)


def test_invalid_identity_inputs() -> None:
    with pytest.raises(ValueError):
        replace(_SCOPE, principal=" ")
    with pytest.raises(ValueError):
        replace(_SCOPE, epoch=False)
    with pytest.raises(ValueError):
        Turn("  ", ())
    with pytest.raises(ValueError):
        EvidenceCache().get(_SCOPE, "🧪" * 65, current=current)
    with pytest.raises(ValueError):
        SessionStore().clear(_SCOPE, "s", expected_version=False, current=current)


def test_clear_during_reauthorization_hides_inflight_turns() -> None:
    store = SessionStore()
    added = store.append(_SCOPE, "chat", _TURN, expected_version=0, current=current)
    count = 0

    def clear_on_handoff() -> ScopeKey:
        nonlocal count
        count += 1
        if count == 2:
            store.clear(_SCOPE, "chat", expected_version=added.version, current=current)
        return _SCOPE

    assert store.read(_SCOPE, "chat", current=clear_on_handoff).turns == ()
    assert store.read(_SCOPE, "chat", current=current).turns == ()


@pytest.mark.parametrize("change", [{"epoch": 18}, {"policy_version": "revoked"}])
def test_deleted_or_revoked_session_cannot_reappear(change: dict[str, object]) -> None:
    store = SessionStore()
    revised = replace(_SCOPE, **change)
    first = store.append(_SCOPE, "chat", _TURN, expected_version=0, current=current)
    checks = iter([_SCOPE, _SCOPE, _SCOPE, revised])
    with pytest.raises(ScopeChangedError):
        store.append(_SCOPE, "chat", _TURN, expected_version=first.version, current=checks.__next__)
    with pytest.raises(ScopeChangedError):
        store.read(_SCOPE, "chat", current=lambda: revised)
    with pytest.raises(RevisionConflictError):
        store.append(
            revised, "chat", _TURN, expected_version=first.version, current=lambda: revised
        )
    assert store.read(revised, "chat", current=lambda: revised) == Session()
    assert store.read(_SCOPE, "chat", current=current) == Session()
