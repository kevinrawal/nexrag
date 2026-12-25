"""Host-bound authorization for the managed SQLite profile."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .access import AccessDeniedError, Action, Grant, Policy, Scope, check
from .contracts import CapabilityError, RetrievalResult
from .state import EvidenceCache, ScopeKey, Session, SessionStore, Turn

if TYPE_CHECKING:
    from ._catalog import Catalog


def _digest(*fields: object) -> str:
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


@dataclass(frozen=True, slots=True, repr=False)
class Binding:
    scope: Scope
    policy: Policy
    dedicated: bool
    cache: EvidenceCache | None
    sessions: SessionStore | None

    @property
    def namespace(self) -> str:
        return _digest(self.scope.tenant, self.scope.collection)

    def operation(self, key: str) -> str:
        return _digest(self.namespace, self.scope.principal, key)

    def authorize(self, action: Action, doc: str | None = None) -> Grant:
        return check(self.policy, self.scope, action, doc)

    def initialize(self, db: sqlite3.Connection) -> None:
        db.execute("CREATE TABLE boundary (dedicated TEXT)")
        db.execute("INSERT INTO boundary VALUES (?)", (self.namespace if self.dedicated else None,))
        db.execute("CREATE TABLE owners (document_id TEXT PRIMARY KEY, namespace TEXT NOT NULL)")
        db.execute("CREATE INDEX by_namespace ON owners(namespace)")
        db.execute("CREATE TABLE epochs (namespace TEXT PRIMARY KEY, epoch INTEGER NOT NULL)")

    def verify(self, db: sqlite3.Connection) -> None:
        expected = self.namespace if self.dedicated else None
        if db.execute("SELECT dedicated FROM boundary").fetchone() != (expected,):
            raise CapabilityError("The catalog is bound to a different storage policy.")

    def require_owner(self, db: sqlite3.Connection, doc: str) -> None:
        if not db.execute(
            "SELECT 1 FROM owners WHERE document_id=? AND namespace=?", (doc, self.namespace)
        ).fetchone():
            raise AccessDeniedError()

    def advance(self, db: sqlite3.Connection, doc: str, created: bool) -> None:
        if created:
            db.execute("INSERT INTO owners VALUES (?,?)", (doc, self.namespace))
        db.execute(
            "INSERT INTO epochs VALUES (?,1) ON CONFLICT(namespace) DO UPDATE SET epoch=epoch+1",
            (self.namespace,),
        )

    def snapshot(self, catalog: Catalog, *, session: bool = False) -> tuple[ScopeKey, Grant]:
        decision = self.authorize("retrieve")
        grants = [decision]
        if session:
            grants.append(self.authorize("session"))
        version = _digest(
            [(g.version, None if g.documents is None else sorted(g.documents)) for g in grants]
        )
        store, epoch = catalog.watermark(self.namespace)
        s = self.scope
        return ScopeKey(store, s.tenant, s.collection, s.principal, version, epoch), decision

    def history(
        self,
        catalog: Catalog,
        session_id: str,
        *,
        turn: Turn | None = None,
        expected_version: int = 0,
        clear: bool = False,
    ) -> Session:
        if self.sessions is None:
            raise CapabilityError("Supply a SessionStore for protected history.")

        def current() -> ScopeKey:
            if clear and self.authorize("clear").documents is not None:
                raise AccessDeniedError()
            return self.snapshot(catalog, session=True)[0]

        original = current()
        if clear:
            return self.sessions.clear(
                original, session_id, expected_version=expected_version, current=current
            )
        if turn is None:
            result = self.sessions.read(original, session_id, current=current)
        else:
            self.validate(catalog, turn)
            result = self.sessions.append(
                original, session_id, turn, expected_version=expected_version, current=current
            )
        for previous in result.turns:
            self.validate(catalog, previous)
        if original != current():
            raise AccessDeniedError()
        return result

    def validate(self, catalog: Catalog, turn: Turn, *, session: bool = True) -> None:
        with catalog._transaction() as db:
            for e in turn.evidence:
                self.authorize("retrieve", e.document_id)
                if session:
                    self.authorize("session", e.document_id)
                self.require_owner(db, e.document_id)
                row = db.execute(
                    """SELECT h.revision,h.source,p.body,p.page,p.start_offset,p.end_offset
                FROM heads h JOIN passages p ON h.content_id=p.content_id
                WHERE h.document_id=? AND p.position=?""",
                    (e.document_id, e.position),
                ).fetchone()
                if row != (e.revision, e.source, e.text, e.page, e.start, e.end):
                    raise AccessDeniedError()

    def retrieve(self, catalog: Catalog, query: str, top_k: int) -> RetrievalResult:
        original, grant = self.snapshot(catalog)

        def current() -> ScopeKey:
            return self.snapshot(catalog)[0]

        key = _digest("scoped-fts5-v1", query, top_k)
        if self.cache is not None:
            hit = self.cache.get(original, key, current=current)
            if hit is not None:
                self.validate(catalog, Turn(query, hit.evidence), session=False)
                if original != current():
                    raise AccessDeniedError()
                return hit
        result = catalog.search(query, top_k, grant)
        if current() != original:
            raise AccessDeniedError()
        if self.cache is not None:
            self.cache.put(original, key, result, current=current)
        if current() != original:
            raise AccessDeniedError()
        return result
