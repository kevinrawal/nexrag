"""One public collection per SQLite file. Each call owns its connection and snapshot."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

from ._local import (
    _MAX_DOCUMENT_CHARS,
    _MAX_QUERY_CHARS,
    _MAX_SOURCE_CHARS,
    _WORD,
    _require_text,
    _terms,
)
from .contracts import (
    CapabilityError,
    CatalogError,
    DocumentNotFoundError,
    Evidence,
    OperationConflictError,
    RetrievalResult,
    RevisionConflictError,
    WriteReceipt,
)
from .sources import Chunk

_APP_ID = 0x4E585247  # NXRG
_VERSION = 2
_BLANK_LINES = re.compile(r"\r?\n(?:[ \t]*\r?\n)+")
_SCHEMA = (
    "CREATE TABLE meta (incarnation TEXT PRIMARY KEY, epoch INTEGER NOT NULL)",
    """CREATE TABLE heads (
           document_id TEXT PRIMARY KEY, generation INTEGER NOT NULL,
           revision TEXT, source TEXT, body TEXT, content_id TEXT UNIQUE
       )""",
    """CREATE TABLE passages (
           id INTEGER PRIMARY KEY, content_id TEXT NOT NULL,
           position INTEGER NOT NULL, body TEXT NOT NULL,
           page INTEGER, start_offset INTEGER, end_offset INTEGER,
           UNIQUE (content_id, position)
       )""",
    "CREATE VIRTUAL TABLE search USING fts5(body)",
    """CREATE TABLE operations (
           operation_key TEXT PRIMARY KEY, fingerprint BLOB NOT NULL,
           document_id TEXT NOT NULL, active_revision TEXT, trace_id TEXT NOT NULL
       )""",
)


def _checkpoint(name: str) -> None:
    """Fault-injection seam for crash and visibility tests."""


def _identity(db: sqlite3.Connection) -> tuple[int, int]:
    return (
        db.execute("PRAGMA application_id").fetchone()[0],
        db.execute("PRAGMA user_version").fetchone()[0],
    )


def _verify(db: sqlite3.Connection) -> str:
    if _identity(db) != (_APP_ID, _VERSION):
        raise CapabilityError("Expected a compatible NexRAG catalog. Check the file and version.")
    row = db.execute("SELECT incarnation FROM meta").fetchone()
    if row is None:
        raise CapabilityError("Missing catalog identity.")
    return str(row[0])


def _open(path: Path, *, create: bool) -> str:
    # The initial WAL switch can return SQLITE_BUSY without honoring busy_timeout.
    deadline = time.monotonic() + 5
    delay = 0.005
    while True:
        try:
            return _initialize(path, create=create)
        except sqlite3.DatabaseError as exc:
            if getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY:
                raise CapabilityError(
                    "Cannot open the SQLite catalog. Check file access and FTS5."
                ) from exc
            if time.monotonic() >= deadline:
                raise CatalogError("Timed out waiting for catalog initialization.") from exc
            time.sleep(delay)
            delay = min(0.1, delay * 2)


def _initialize(path: Path, *, create: bool) -> str:
    """Initialize only empty files. Recheck the header after acquiring the writer lock."""
    uri = path.as_uri() + ("?mode=rwc" if create else "?mode=rw")
    with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db:
        if create and _identity(db) == (0, 0):
            with db:
                db.execute("BEGIN IMMEDIATE")
                if _identity(db) == (0, 0):
                    if db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
                        raise CapabilityError("Refusing to initialize a foreign database.")
                    for sql in _SCHEMA:
                        db.execute(sql)
                    db.execute("INSERT INTO meta VALUES (?, 0)", (uuid4().hex,))
                    db.execute(f"PRAGMA application_id = {_APP_ID}")
                    db.execute(f"PRAGMA user_version = {_VERSION}")
        if _identity(db) == (_APP_ID, 1):
            # Serialize the upgrade with writes. An old open client checks the
            # version inside every transaction, so cannot publish after cutover.
            with db:
                db.execute("BEGIN IMMEDIATE")
                if _identity(db) == (_APP_ID, 1):
                    for column in ("page", "start_offset", "end_offset"):
                        db.execute(f"ALTER TABLE passages ADD COLUMN {column} INTEGER")
                    db.execute(f"PRAGMA user_version = {_VERSION}")
        incarnation = _verify(db)
        db.execute("SELECT rowid FROM search LIMIT 0")
        if db.execute("PRAGMA journal_mode = WAL").fetchone()[0] != "wal":
            raise CapabilityError("The SQLite catalog requires WAL mode.")
        return incarnation


def _receipt(
    db: sqlite3.Connection, key: str, fingerprint: bytes | None = None
) -> WriteReceipt | None:
    row = db.execute(
        "SELECT fingerprint, document_id, active_revision, trace_id FROM operations "
        "WHERE operation_key = ?",
        (key,),
    ).fetchone()
    if row is None:
        return None
    if fingerprint is not None and row[0] != fingerprint:
        raise OperationConflictError("The operation key already identifies a different request.")
    return WriteReceipt(document_id=row[1], active_revision=row[2], trace_id=row[3])


def _index_terms(text: str) -> str:
    # Apply the query tokenizer while keeping repeated terms for BM25.
    return " ".join(_WORD.findall(text.casefold()))


def _replace_passages(
    db: sqlite3.Connection,
    previous: str | None,
    content_id: str | None,
    body: str | None,
    chunks: tuple[Chunk, ...] | None,
) -> None:
    """Stage immutable positions separately. Only published content contributes to BM25."""
    if body is not None:
        if chunks is None:
            parts = (part for part in _BLANK_LINES.split(body) if part.strip())
            db.executemany(
                "INSERT INTO passages (content_id, position, body) VALUES (?, ?, ?)",
                ((content_id, i, part) for i, part in enumerate(parts)),
            )
        else:
            db.executemany(
                "INSERT INTO passages (content_id, position, body, page, start_offset, end_offset) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ((content_id, i, c.text, c.page, c.start, c.end) for i, c in enumerate(chunks)),
            )
    _checkpoint("staged")
    if previous is not None:
        db.execute(
            "DELETE FROM search WHERE rowid IN (SELECT id FROM passages WHERE content_id = ?)",
            (previous,),
        )
        db.execute("DELETE FROM passages WHERE content_id = ?", (previous,))
    if content_id is not None:
        db.create_function("index_terms", 1, _index_terms)
        db.execute(
            "INSERT INTO search (rowid, body) "
            "SELECT id, index_terms(body) FROM passages WHERE content_id = ?",
            (content_id,),
        )


def _publish(
    db: sqlite3.Connection,
    document_id: str,
    expected_revision: str | None,
    text: str | None,
    source: str | None,
    deleting: bool,
    chunks: tuple[Chunk, ...] | None,
) -> WriteReceipt:
    """Publish under BEGIN IMMEDIATE, retaining a head generation after deletion."""
    previous = None
    old_text = None
    if expected_revision is not None:
        head = db.execute(
            "SELECT revision, source, body, content_id FROM heads WHERE document_id = ?",
            (document_id,),
        ).fetchone()
        if head is None or head[0] is None:
            raise DocumentNotFoundError("Document not found.")
        if head[0] != expected_revision:
            raise RevisionConflictError("The document has changed since the supplied revision.")
        old_text, previous = head[2], head[3]
        if not deleting:
            source = head[1] if source is None else source
            text = old_text if text is None else text

    revision = None if deleting else uuid4().hex
    if text == old_text:
        # Metadata-only publication reuses the immutable passage set and its FTS rows.
        content_id = previous
        _checkpoint("staged")
    else:
        content_id = revision
        _replace_passages(db, previous, content_id, text, chunks)

    if expected_revision is None:
        db.execute(
            "INSERT INTO heads VALUES (?, 1, ?, ?, ?, ?)",
            (document_id, revision, source, text, content_id),
        )
    else:
        changed = db.execute(
            """UPDATE heads SET generation = generation + 1, revision = ?, source = ?,
                      body = ?, content_id = ? WHERE document_id = ? AND revision = ?""",
            (revision, source, text, content_id, document_id, expected_revision),
        )
        if changed.rowcount != 1:
            raise RevisionConflictError("Document changed during publication.")
    db.execute("UPDATE meta SET epoch = epoch + 1")
    return WriteReceipt(document_id=document_id, active_revision=revision, trace_id=uuid4().hex)


class Catalog:
    """Synchronous, single-host FTS5 catalog. Durable operation keys never expire."""

    def __init__(self, path: Path, *, create: bool = False) -> None:
        path = path.resolve()
        self._uri = path.as_uri() + "?mode=rw"
        self._incarnation = _open(path, create=create)

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        # mode=rw prevents a removed catalog from silently becoming an empty one.
        try:
            with closing(sqlite3.connect(self._uri, uri=True, isolation_level=None)) as db, db:
                db.execute("PRAGMA synchronous = FULL")
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                if _verify(db) != self._incarnation:
                    raise CapabilityError("The catalog was replaced. Reopen the client.")
                yield db
        except sqlite3.DatabaseError as exc:
            raise CatalogError(
                "SQLite operation failed. Check the durable receipt before retrying a write."
            ) from exc

    def receipt(self, operation_key: str) -> WriteReceipt | None:
        with self._transaction() as db:
            return _receipt(db, operation_key)

    def ingest(self, text: str, *, source: str | None = None, operation_key: str) -> WriteReceipt:
        _require_text(text, "text", _MAX_DOCUMENT_CHARS)
        return self._write("ingest", operation_key, None, None, text, source)

    def ingest_chunks(
        self, chunks: tuple[Chunk, ...], digest: str, *, source: str, operation_key: str
    ) -> WriteReceipt:
        return self._write(
            "ingest",
            operation_key,
            None,
            None,
            "".join(c.text for c in chunks),
            source,
            chunks,
            digest,
        )

    def update(
        self,
        document_id: str,
        text: str | None,
        *,
        expected_revision: str,
        source: str | None = None,
        operation_key: str,
    ) -> WriteReceipt:
        if text is None and source is None:
            raise ValueError("Provide text or a source label to update.")
        if text is not None:
            _require_text(text, "text", _MAX_DOCUMENT_CHARS)
        return self._write("update", operation_key, document_id, expected_revision, text, source)

    def delete(
        self, document_id: str, *, expected_revision: str, operation_key: str
    ) -> WriteReceipt:
        return self._write("delete", operation_key, document_id, expected_revision, None, None)

    def _write(
        self,
        action: str,
        key: str,
        document_id: str | None,
        expected_revision: str | None,
        text: str | None,
        source: str | None,
        chunks: tuple[Chunk, ...] | None = None,
        digest: str | None = None,
    ) -> WriteReceipt:
        if action != "ingest":
            if document_id is None or expected_revision is None:
                raise ValueError("Both document_id and expected_revision are required.")
            _require_text(document_id, "document_id", 128)
            _require_text(expected_revision, "expected_revision", 128)
        if source is not None:
            _require_text(source, "source", _MAX_SOURCE_CHARS)
        fields: list[object] = [action, document_id, expected_revision, text, source]
        if chunks is not None:
            fields.append(digest)
            fields.append([(c.page, c.start, c.end) for c in chunks])
        request = json.dumps(fields, ensure_ascii=False)
        try:
            fingerprint = hashlib.sha256(request.encode()).digest()
        except UnicodeEncodeError:
            raise ValueError("Document fields must be valid UTF-8.") from None
        with self._transaction(write=True) as db:
            saved = _receipt(db, key, fingerprint)
            if saved is not None:
                return saved
            result = _publish(
                db,
                document_id or uuid4().hex,
                expected_revision,
                text,
                source,
                action == "delete",
                chunks,
            )
            db.execute(
                "INSERT INTO operations VALUES (?, ?, ?, ?, ?)",
                (key, fingerprint, result.document_id, result.active_revision, result.trace_id),
            )
            _checkpoint("before_commit")
        _checkpoint("after_commit")
        return result

    def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        """Match literal terms with OR. Higher scores are better (negated FTS5 BM25)."""
        _require_text(query, "query", _MAX_QUERY_CHARS)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 100:
            raise ValueError("top_k must be an integer between 1 and 100.")

        expression = " OR ".join(f'"{word}"' for word in sorted(_terms(query)))
        with self._transaction() as db:
            rows = (
                db.execute(
                    """SELECT h.document_id, h.revision, h.source, p.body, p.position, -search.rank, p.page, p.start_offset, p.end_offset
                   FROM search
                   JOIN passages p ON p.id = search.rowid
                   JOIN heads h ON h.content_id = p.content_id
                   WHERE search MATCH ?
                   ORDER BY search.rank, h.rowid, p.position LIMIT ?""",
                    (expression, top_k),
                )
                if expression
                else ()
            )
            evidence = tuple(
                Evidence(
                    document_id=doc,
                    revision=rev,
                    source=label,
                    text=body,
                    position=position,
                    score=score,
                    page=page,
                    start=start,
                    end=end,
                )
                for doc, rev, label, body, position, score, page, start, end in rows
            )
        return RetrievalResult(evidence=evidence, trace_id=uuid4().hex)
