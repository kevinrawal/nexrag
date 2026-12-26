"""Public, single-collection PostgreSQL adapter for trusted application workers.

One worker exclusively borrows one idle synchronous psycopg connection. The
caller owns the connection, transport configuration and server limits. The
adapter never commits pre-existing transactions or closes borrowed resources.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Literal
from uuid import uuid4

from ._clients import _worker
from ._local import _MAX_DOCUMENT_CHARS, _MAX_QUERY_CHARS, _MAX_SOURCE_CHARS, _require_text, _terms
from .contracts import (
    CapabilityError,
    CapacityError,
    CatalogError,
    DocumentNotFoundError,
    Evidence,
    OperationConflictError,
    RetrievalResult,
    RevisionConflictError,
    WriteReceipt,
)
from .sources import Chunk

Encoder = Literal["casefold-v1", "accentfold-v1"]
_ENCODERS = ("casefold-v1", "accentfold-v1")
_DDL = (
    "CREATE SCHEMA nexrag_catalog",
    """CREATE TABLE nexrag_catalog.meta (
           singleton boolean PRIMARY KEY CHECK (singleton), version integer NOT NULL,
           incarnation text NOT NULL, epoch bigint NOT NULL, generation text NOT NULL,
           encoder text NOT NULL)""",
    """CREATE TABLE nexrag_catalog.documents (
           id text PRIMARY KEY, revision text UNIQUE, source text, manifest bytea,
           CHECK ((revision IS NULL) = (manifest IS NULL)))""",
    """CREATE TABLE nexrag_catalog.chunks (
           doc text REFERENCES nexrag_catalog.documents, ordinal integer NOT NULL,
           body text NOT NULL, page integer, start_offset integer, end_offset integer,
           PRIMARY KEY(doc, ordinal))""",
    """CREATE TABLE nexrag_catalog.postings (
           generation text, doc text, ordinal integer, tokens text[] NOT NULL,
           PRIMARY KEY(generation, doc, ordinal))""",
    "CREATE INDEX ON nexrag_catalog.postings USING gin(tokens)",
    """CREATE TABLE nexrag_catalog.operations (
           key text PRIMARY KEY, fingerprint bytea NOT NULL,
           doc text REFERENCES nexrag_catalog.documents, revision text, trace text NOT NULL)""",
)


@dataclass(frozen=True, slots=True)
class _State:
    incarnation: str
    epoch: int
    generation: str
    encoder: Encoder


def _state(db: Any, lock: Literal["read", "write", "snapshot"]) -> _State:
    sql = "SELECT version, incarnation, epoch, generation, encoder FROM nexrag_catalog.meta WHERE singleton"
    if lock == "write":
        sql += " FOR UPDATE"
    elif lock == "read":
        sql += " FOR SHARE"
    row = db.execute(sql).fetchone()
    if not row or row[0] != 1 or row[4] not in _ENCODERS:
        raise CapabilityError("Incompatible PostgreSQL catalog.")
    return _State(*row[1:])


def _text(value: str, name: str, limit: int) -> None:
    _require_text(value, name, limit)
    if "\x00" in value:
        raise ValueError("PostgreSQL text cannot contain NUL.")
    try:
        value.encode()
    except UnicodeEncodeError:
        raise ValueError("PostgreSQL text must be valid UTF-8.") from None


def _tokens(text: str, encoder: Encoder) -> list[str]:
    if encoder == "accentfold-v1":
        text = "".join(
            c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c)
        )
    # Keep every GIN key bounded, including unusually long unbroken words.
    return sorted(hashlib.sha256(term.encode()).hexdigest() for term in _terms(text))


def _digest(value: object) -> bytes:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).digest()


def _manifest(chunks: tuple[Chunk, ...]) -> bytes:
    return _digest([(c.text, c.page, c.start, c.end) for c in chunks])


def _paragraphs(text: str) -> tuple[Chunk, ...]:
    _text(text, "text", _MAX_DOCUMENT_CHARS)
    parts = re.split(r"\r?\n(?:[ \t]*\r?\n)+", text)
    start = 0
    chunks = []
    for part in parts:
        if part.strip():
            start = text.index(part, start)
            chunks.append(Chunk(part, None, start, start + len(part)))
            start += len(part)
    return tuple(chunks)


def _read_receipt(db: Any, key: str, fingerprint: bytes | None = None) -> WriteReceipt | None:
    row = db.execute(
        "SELECT fingerprint, doc, revision, trace FROM nexrag_catalog.operations WHERE key=%s",
        (key,),
    ).fetchone()
    if row is None:
        return None
    if fingerprint is not None and row[0] != fingerprint:
        raise OperationConflictError("Operation key belongs to a different request.")
    return WriteReceipt(*row[1:])


def _verify_document(db: Any, state: _State, doc: str, manifest: bytes | None) -> None:
    rows = db.execute(
        """SELECT c.ordinal, c.body, c.page, c.start_offset, c.end_offset, p.tokens
           FROM nexrag_catalog.chunks c LEFT JOIN nexrag_catalog.postings p
           ON p.doc=c.doc AND p.ordinal=c.ordinal AND p.generation=%s
           WHERE c.doc=%s ORDER BY c.ordinal""",
        (state.generation, doc),
    ).fetchall()
    count = db.execute(
        "SELECT count(*) FROM nexrag_catalog.postings WHERE generation=%s AND doc=%s",
        (state.generation, doc),
    ).fetchone()[0]
    actual = _digest([row[1:5] for row in rows]) if rows else None
    if (
        actual != manifest
        or count != len(rows)
        or any(
            row[0] != i or row[5] != _tokens(row[1], state.encoder) for i, row in enumerate(rows)
        )
    ):
        raise CatalogError("PostgreSQL passage or index membership failed verification.")


def _index(db: Any, generation: str, encoder: Encoder, doc: str, chunks: tuple[Chunk, ...]) -> None:
    with db.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO nexrag_catalog.postings VALUES (%s,%s,%s,%s)",
            [(generation, doc, i, _tokens(c.text, encoder)) for i, c in enumerate(chunks)],
        )


class PostgresCatalog:
    """Explicit public profile. Use create=True once on an empty dedicated schema."""

    def __init__(self, connection: Any, *, create: bool = False) -> None:
        try:
            self._driver = import_module("psycopg")
        except ImportError:
            raise CapabilityError("Install nexrag[postgres] for PostgreSQL.") from None
        if not isinstance(connection, self._driver.Connection):
            raise TypeError("Supply a synchronous psycopg connection.")
        if connection.row_factory is not self._driver.rows.tuple_row:
            raise CapabilityError("PostgreSQL requires the default tuple row factory.")
        self._connection = connection
        self._pid = os.getpid()
        self._lock = threading.Lock()
        with self._transaction() as db:
            if create:
                for statement in _DDL:
                    db.execute(statement)
                db.execute(
                    "INSERT INTO nexrag_catalog.meta VALUES (true,1,%s,0,%s,'casefold-v1')",
                    (uuid4().hex, uuid4().hex),
                )
            self._bound = _state(db, "read")

    @contextmanager
    def _transaction(self) -> Iterator[Any]:
        if self._pid != os.getpid():
            raise CapabilityError("Open a new PostgreSQL connection after fork.")
        with self._lock:
            db = self._connection
            if db.info.transaction_status != self._driver.pq.TransactionStatus.IDLE:
                raise CapabilityError("The borrowed PostgreSQL connection must be idle.")
            try:
                with db.transaction():
                    db.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
                    db.execute("SET LOCAL search_path = pg_catalog")
                    db.execute("SET LOCAL synchronous_commit = on")
                    yield db
                return
            except self._driver.Error:
                pass
            raise CatalogError("PostgreSQL operation failed. Check the receipt before retrying.")

    def _current(self, db: Any, lock: Literal["read", "write", "snapshot"]) -> _State:
        state = _state(db, lock)
        if state.incarnation != self._bound.incarnation:
            raise CapabilityError("The catalog was restored. Reopen the worker.")
        if state.generation != self._bound.generation or state.encoder != self._bound.encoder:
            raise RevisionConflictError("The index generation changed. Reopen the worker.")
        return state

    @staticmethod
    async def run_async[**P, T](operation: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        """Offload a blocking call. Drain it before propagating caller cancellation."""
        return await _worker(operation, *args, **kwargs)

    def receipt(self, operation_key: str) -> WriteReceipt | None:
        _text(operation_key, "operation_key", 128)
        with self._transaction() as db:
            self._current(db, "read")
            return _read_receipt(db, operation_key)

    def ingest(self, text: str, *, source: str | None = None, operation_key: str) -> WriteReceipt:
        return self._write(operation_key, None, None, source, _paragraphs(text), _digest(text))

    def ingest_chunks(
        self, chunks: tuple[Chunk, ...], digest: str, *, source: str, operation_key: str
    ) -> WriteReceipt:
        """Publish validated parser output with an original-input fingerprint."""
        _text(digest, "digest", 128)
        if type(chunks) is not tuple or not chunks or len(chunks) > 1024:
            raise CapacityError("Supply up to 1024 immutable passages.")
        if sum(len(c.text) for c in chunks) > _MAX_DOCUMENT_CHARS:
            raise CapacityError("Invalid PostgreSQL document size.")
        if not any(c.text.strip() for c in chunks):
            raise ValueError("Supply nonblank passages.")
        for chunk in chunks:
            if (
                not chunk.text
                or "\x00" in chunk.text
                or type(chunk.start) is not int
                or type(chunk.end) is not int
                or not 0 <= chunk.start < chunk.end <= 2**31 - 1
                or chunk.end - chunk.start != len(chunk.text)
                or (
                    chunk.page is not None
                    and (type(chunk.page) is not int or not 1 <= chunk.page <= 2**31 - 1)
                )
            ):
                raise ValueError("Invalid chunk or location.")
        return self._write(
            operation_key, None, None, source, chunks, _digest(("structured", digest))
        )

    def update(
        self,
        document_id: str,
        text: str | None = None,
        *,
        expected_revision: str,
        source: str | None = None,
        operation_key: str,
    ) -> WriteReceipt:
        _text(document_id, "document_id", 128)
        _text(expected_revision, "expected_revision", 128)
        if text is None and source is None:
            raise ValueError("Supply replacement text or a new label.")
        chunks = _paragraphs(text) if text is not None else None
        return self._write(
            operation_key, document_id, expected_revision, source, chunks, _digest(text)
        )

    def delete(
        self, document_id: str, *, expected_revision: str, operation_key: str
    ) -> WriteReceipt:
        _text(document_id, "document_id", 128)
        _text(expected_revision, "expected_revision", 128)
        return self._write(operation_key, document_id, expected_revision, None, (), _digest(None))

    def _write(
        self,
        key: str,
        target: str | None,
        expected: str | None,
        source: str | None,
        chunks: tuple[Chunk, ...] | None,
        raw: bytes,
    ) -> WriteReceipt:
        _text(key, "operation_key", 128)
        if source is not None:
            _text(source, "source", _MAX_SOURCE_CHARS)
        if chunks and len(chunks) > 1024:
            raise CapacityError("At most 1024 passages per document.")
        manifest = _manifest(chunks) if chunks else None
        fingerprint = _digest(
            [target, expected, source, raw.hex(), manifest.hex() if manifest else None]
        )
        with self._transaction() as db:
            state = self._current(db, "write")
            saved = _read_receipt(db, key, fingerprint)
            if saved is not None:
                return saved
            doc = target or uuid4().hex
            revision = None if chunks == () else uuid4().hex
            if target is None:
                db.execute("INSERT INTO nexrag_catalog.documents (id) VALUES (%s)", (doc,))
            else:
                current = db.execute(
                    "SELECT revision,source,manifest FROM nexrag_catalog.documents WHERE id=%s",
                    (doc,),
                ).fetchone()
                if current is None or current[0] is None:
                    raise DocumentNotFoundError("Document not found.")
                if current[0] != expected:
                    raise RevisionConflictError("The expected revision is stale.")
                if source is None and revision is not None:
                    source = current[1]
                if chunks is None:
                    manifest = current[2]
            if chunks is not None:
                db.execute(
                    "DELETE FROM nexrag_catalog.postings WHERE generation=%s AND doc=%s",
                    (state.generation, doc),
                )
                db.execute("DELETE FROM nexrag_catalog.chunks WHERE doc=%s", (doc,))
                if chunks:
                    with db.cursor() as cursor:
                        cursor.executemany(
                            "INSERT INTO nexrag_catalog.chunks VALUES (%s,%s,%s,%s,%s,%s)",
                            [
                                (doc, i, c.text, c.page, c.start, c.end)
                                for i, c in enumerate(chunks)
                            ],
                        )
                    _index(db, state.generation, state.encoder, doc, chunks)
            _verify_document(db, state, doc, manifest)
            db.execute(
                "UPDATE nexrag_catalog.documents SET revision=%s,source=%s,manifest=%s WHERE id=%s",
                (revision, source, manifest, doc),
            )
            trace = uuid4().hex
            db.execute("UPDATE nexrag_catalog.meta SET epoch=epoch+1")
            db.execute(
                "INSERT INTO nexrag_catalog.operations VALUES (%s,%s,%s,%s,%s)",
                (key, fingerprint, doc, revision, trace),
            )
        return WriteReceipt(doc, revision, trace)

    def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        _text(query, "query", _MAX_QUERY_CHARS)
        if type(top_k) is not int or not 1 <= top_k <= 100:
            raise ValueError("top_k must be an integer between 1 and 100.")
        with self._transaction() as db:
            state = self._current(db, "read")
            terms = _tokens(query, state.encoder)
            rows = db.execute(
                """SELECT d.id, d.revision, d.source, c.body, c.ordinal,
                       (SELECT count(*) FROM unnest(p.tokens) t WHERE t=ANY(%s::text[])),
                       c.page, c.start_offset, c.end_offset
                   FROM nexrag_catalog.postings p JOIN nexrag_catalog.chunks c
                       ON c.doc=p.doc AND c.ordinal=p.ordinal
                   JOIN nexrag_catalog.documents d ON d.id=c.doc
                   WHERE p.generation=%s AND d.revision IS NOT NULL AND p.tokens && %s::text[]
                   ORDER BY 6 DESC, d.id, c.ordinal LIMIT %s""",
                (terms, state.generation, terms, top_k),
            )
            evidence = tuple(
                Evidence(r[0], r[1], r[2], r[3], r[4], r[5] / len(terms), r[6], r[7], r[8])
                for r in rows
            )
            return RetrievalResult(evidence, uuid4().hex)

    def migrate(self, encoder: Encoder) -> None:
        """Build a lexical generation alongside the current one. Retry on any intervening edit."""
        if encoder not in _ENCODERS:
            raise ValueError("Unsupported lexical encoder.")
        with self._transaction() as db:
            start = self._current(db, "snapshot")
            generation = uuid4().hex
            with db.cursor(name="migration") as documents:
                documents.execute(
                    "SELECT id FROM nexrag_catalog.documents WHERE revision IS NOT NULL"
                )
                for (doc,) in documents:
                    rows = db.execute(
                        "SELECT body,page,start_offset,end_offset FROM nexrag_catalog.chunks WHERE doc=%s ORDER BY ordinal",
                        (doc,),
                    )
                    _index(db, generation, encoder, doc, tuple(Chunk(*r) for r in rows))
            if self._current(db, "write") != start:
                raise RevisionConflictError("The collection changed during migration.")
            db.execute(
                "UPDATE nexrag_catalog.meta SET generation=%s,encoder=%s,epoch=epoch+1",
                (generation, encoder),
            )
            self._verify_all(db, _state(db, "write"))
            db.execute(
                "DELETE FROM nexrag_catalog.postings WHERE generation=%s", (start.generation,)
            )

    def _verify_all(self, db: Any, state: _State) -> None:
        with db.cursor(name="verification") as documents:
            documents.execute("SELECT id,manifest FROM nexrag_catalog.documents")
            for doc, manifest in documents:
                _verify_document(db, state, doc, manifest)
        if db.execute(
            """SELECT 1 FROM nexrag_catalog.postings p LEFT JOIN nexrag_catalog.documents d
               ON p.doc=d.id WHERE p.generation=%s AND d.id IS NULL LIMIT 1""",
            (state.generation,),
        ).fetchone():
            raise CatalogError("Dangling PostgreSQL index membership.")

        if db.execute(
            """SELECT 1 FROM nexrag_catalog.documents d WHERE NOT EXISTS (
                SELECT 1 FROM nexrag_catalog.operations o WHERE o.doc=d.id
                AND o.revision IS NOT DISTINCT FROM d.revision) LIMIT 1"""
        ).fetchone():
            raise CatalogError("Missing PostgreSQL publication receipt.")

    def adopt_restored(self) -> None:
        """Verify an offline restored catalog and fence all handles before reopening it."""
        with self._transaction() as db:
            state = self._current(db, "write")
            self._verify_all(db, state)
            db.execute(
                "UPDATE nexrag_catalog.meta SET incarnation=%s,epoch=epoch+1", (uuid4().hex,)
            )
