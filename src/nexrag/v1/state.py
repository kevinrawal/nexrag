"""Bounded process-local state for authorized evidence and conversation snapshots.

The host must advance the policy version or epoch whenever visibility changes.
A current-scope check must use fresh authority, including every contributing head.
All callback invocations and payload conversions run outside the store lock.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from uuid import uuid4

from nexrag.exceptions import NexRAGError

from .contracts import CapacityError, Evidence, RetrievalResult, RevisionConflictError


class ScopeChangedError(NexRAGError):
    """The original access decision can no longer be confirmed."""


@dataclass(frozen=True, slots=True, repr=False)
class ScopeKey:
    """An authoritative publication snapshot. Never accept this value from a user."""

    store: str
    tenant: str
    collection: str
    principal: str
    policy_version: str
    epoch: int

    def __post_init__(self) -> None:
        for label in (
            self.store,
            self.tenant,
            self.collection,
            self.principal,
            self.policy_version,
        ):
            if type(label) is not str or not label.strip() or len(label) > 1024:
                raise ValueError(
                    "Scope identifiers must be nonblank strings up to 1024 characters."
                )
        if type(self.epoch) is not int or self.epoch < 0:
            raise ValueError("Expected a nonnegative publication epoch.")


type CurrentScope = Callable[[], ScopeKey]
type _Key = tuple[bytes, bytes]


@dataclass(frozen=True, slots=True)
class Turn:
    """One exchange with the exact evidence it used."""

    question: str = field(repr=False)
    evidence: tuple[Evidence, ...] = field(repr=False)
    answer: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if type(self.question) is not str or not self.question.strip():
            raise ValueError("Provide a nonblank question.")
        if self.answer is not None and type(self.answer) is not str:
            raise ValueError("Answer must be text or None.")
        if type(self.evidence) is not tuple or any(type(e) is not Evidence for e in self.evidence):
            raise ValueError("Provide an immutable sequence of evidence.")


@dataclass(frozen=True, slots=True)
class Session:
    """Zero means absent. Other versions are opaque optimistic concurrency tokens."""

    version: int = 0
    turns: tuple[Turn, ...] = field(default=(), repr=False)


def _authorize(scope: ScopeKey, current: CurrentScope) -> None:
    try:
        fresh = current()
    except Exception:
        raise ScopeChangedError("Unable to confirm current access.") from None
    if inspect.iscoroutine(fresh):
        fresh.close()
    if type(fresh) is not ScopeKey or type(scope) is not ScopeKey or fresh != scope:
        raise ScopeChangedError("The authorization or publication snapshot changed.")


def _encode(data: object) -> bytes:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _namespace(scope: ScopeKey) -> bytes:
    return hashlib.sha256(_encode(asdict(scope))).digest()


def _key(scope: ScopeKey, identifier: str) -> _Key:
    if type(identifier) is not str or not identifier.strip() or len(identifier.encode()) > 256:
        raise ValueError("Expected a nonblank key of at most 256 UTF-8 bytes.")
    return _namespace(scope), hashlib.sha256(identifier.encode()).digest()


@dataclass(frozen=True, slots=True, repr=False)
class _Entry:
    data: bytes
    deadline: float
    version: int = 0

    @property
    def size(self) -> int:
        # Charge both fixed-width key digests alongside retained serialized bytes.
        return 64 + len(self.data)


class _BoundedState:
    """LRU with absolute TTL. Byte budget counts serialized payloads and key digests."""

    def __init__(
        self,
        *,
        max_bytes: int = 4_194_304,
        max_entries: int = 512,
        ttl_seconds: float = 300,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if any(type(limit) is not int or limit <= 0 for limit in (max_bytes, max_entries)):
            raise ValueError("Use positive integer storage limits.")
        if (
            type(ttl_seconds) not in (int, float)
            or not math.isfinite(ttl_seconds)
            or ttl_seconds <= 0
        ):
            raise ValueError("Use a finite positive TTL.")
        self._max_bytes = max_bytes
        self._max_entries = max_entries
        self._ttl = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[_Key, _Entry] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def _remove(self, key: _Key) -> None:
        previous = self._entries.pop(key, None)
        if previous is not None:
            self._bytes -= previous.size

    def _expire(self, now: float) -> None:
        for key in [k for k, v in self._entries.items() if v.deadline <= now]:
            self._remove(key)

    def _lookup(self, key: _Key) -> _Entry | None:
        now = self._clock()
        with self._lock:
            self._expire(now)
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def _confirm(self, scope: ScopeKey, key: _Key, entry: _Entry, current: CurrentScope) -> bool:
        """Do not hand off content that was cleared or expired during authorization."""
        _authorize(scope, current)
        now = self._clock()
        with self._lock:
            return self._entries.get(key) is entry and now < entry.deadline

    def _publish(
        self,
        scope: ScopeKey,
        key: _Key,
        data: bytes,
        current: CurrentScope,
        expected_version: int | None = None,
    ) -> _Entry:
        _authorize(scope, current)
        now = self._clock()
        entry = _Entry(data, now + self._ttl, 0 if expected_version is None else uuid4().int)
        if entry.size > self._max_bytes:
            raise CapacityError("State exceeds the storage budget.")
        with self._lock:
            self._expire(now)
            old = self._entries.get(key)
            if expected_version is not None and (old.version if old else 0) != expected_version:
                raise RevisionConflictError("Session changed. Read it again before writing.")
            self._remove(key)
            while (
                len(self._entries) >= self._max_entries
                or self._bytes + entry.size > self._max_bytes
            ):
                self._remove(next(iter(self._entries)))
            self._entries[key] = entry
            self._bytes += entry.size
        try:
            _authorize(scope, current)
        except ScopeChangedError:
            with self._lock:
                if self._entries.get(key) is entry:
                    self._remove(key)
            raise
        return entry


class EvidenceCache(_BoundedState):
    """Exact reuse only. Host keys must fingerprint the full query, options and plan."""

    def get(self, scope: ScopeKey, key: str, *, current: CurrentScope) -> RetrievalResult | None:
        _authorize(scope, current)
        identity = _key(scope, key)
        entry = self._lookup(identity)
        if entry is None:
            return None
        evidence = tuple(Evidence(**item) for item in json.loads(entry.data))
        result = RetrievalResult(evidence=evidence, trace_id=uuid4().hex)
        return result if self._confirm(scope, identity, entry, current) else None

    def put(
        self, scope: ScopeKey, key: str, result: RetrievalResult, *, current: CurrentScope
    ) -> bool:
        """Do not retain request IDs. Oversized results bypass caching."""
        _authorize(scope, current)
        identity = _key(scope, key)
        data = _encode([asdict(item) for item in result.evidence])
        try:
            self._publish(scope, identity, data, current)
        except CapacityError:
            return False
        return True

    def clear(self, scope: ScopeKey, *, current: CurrentScope) -> None:
        _authorize(scope, current)
        namespace = _namespace(scope)
        with self._lock:
            for key in [k for k in self._entries if k[0] == namespace]:
                self._remove(key)


def _session(entry: _Entry) -> Session:
    turns = tuple(
        Turn(item["question"], tuple(Evidence(**e) for e in item["evidence"]), item["answer"])
        for item in json.loads(entry.data)
    )
    return Session(entry.version, turns)


class SessionStore(_BoundedState):
    """Discard derived history on any scope change. Compare versions on all mutations."""

    def read(self, scope: ScopeKey, session_id: str, *, current: CurrentScope) -> Session:
        _authorize(scope, current)
        identity = _key(scope, session_id)
        entry = self._lookup(identity)
        if entry is None:
            return Session()
        result = _session(entry)
        return result if self._confirm(scope, identity, entry, current) else Session()

    def append(
        self,
        scope: ScopeKey,
        session_id: str,
        turn: Turn,
        *,
        expected_version: int,
        current: CurrentScope,
    ) -> Session:
        previous = self.read(scope, session_id, current=current)
        if type(expected_version) is not int or previous.version != expected_version:
            raise RevisionConflictError("Session changed. Read it again before appending.")
        if type(turn) is not Turn:
            raise ValueError("Provide a validated turn.")
        data = _encode([asdict(t) for t in (*previous.turns, turn)])
        identity = _key(scope, session_id)
        entry = self._publish(scope, identity, data, current, expected_version)
        result = _session(entry)
        if not self._confirm(scope, identity, entry, current):
            raise RevisionConflictError("Session changed before disclosure. Read it again.")
        return result

    def clear(
        self,
        scope: ScopeKey,
        session_id: str,
        *,
        expected_version: int,
        current: CurrentScope,
    ) -> Session:
        if type(expected_version) is not int:
            raise ValueError("Provide the current session version.")
        entry = self._publish(scope, _key(scope, session_id), b"[]", current, expected_version)
        return Session(entry.version)
