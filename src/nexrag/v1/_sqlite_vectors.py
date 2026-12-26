"""Optional passage-vector storage inside a public SQLite catalog."""

import hashlib
import sqlite3
import struct
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager

from ._vector_reuse import (
    CatalogVersion,
    SQLiteVectorProfile,
    Vector,
    VectorKey,
    VectorStoreError,
    validate_vector,
)
from .contracts import CatalogError
from .state import ScopeChangedError

_SCHEMA = """CREATE TABLE vector_cache_v1 (
    catalog_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    revision TEXT NOT NULL,
    position INTEGER NOT NULL,
    encoder_id TEXT NOT NULL,
    encoder_revision TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    input_transform_id TEXT NOT NULL,
    approved_input_digest BLOB NOT NULL,
    vector BLOB NOT NULL,
    published INTEGER NOT NULL,
    PRIMARY KEY (
        catalog_id, document_id, revision, position, encoder_id, encoder_revision,
        dimensions, input_transform_id, approved_input_digest
    )
)"""
_FIELDS = (
    "catalog_id, document_id, revision, position, encoder_id, encoder_revision, "
    "dimensions, input_transform_id, approved_input_digest"
)
_MATCH_KEY = (
    "catalog_id = ? AND document_id = ? AND revision = ? AND position = ? AND encoder_id = ? "
    "AND encoder_revision = ? AND dimensions = ? AND input_transform_id = ? "
    "AND approved_input_digest = ?"
)
_ACTIVE_PASSAGE = """
    SELECT p.body FROM heads AS h JOIN passages AS p ON p.content_id = h.content_id
    WHERE h.document_id = ? AND h.revision = ? AND p.position = ?
"""


def _key_values(key: VectorKey) -> tuple[str, str, str, int, str, str, int, str, bytes]:
    return (
        key.catalog_id,
        key.document_id,
        key.revision,
        key.position,
        key.encoder_id,
        key.encoder_revision,
        key.dimensions,
        key.input_transform_id,
        key.approved_input_digest,
    )


def _validate_key(key: VectorKey) -> None:
    SQLiteVectorProfile(
        key.encoder_id, key.encoder_revision, key.dimensions, key.input_transform_id
    )
    if (
        any(
            type(value) is not str or not value
            for value in (key.catalog_id, key.document_id, key.revision)
        )
        or type(key.position) is not int
        or not 0 <= key.position <= 2**63 - 1
        or type(key.approved_input_digest) is not bytes
        or len(key.approved_input_digest) != 32
    ):
        raise ValueError("Invalid passage vector key.")


def _check_version(db: sqlite3.Connection, catalog_id: str, epoch: int | None = None) -> None:
    row = db.execute("SELECT incarnation, epoch FROM meta").fetchone()
    if row is None or row[0] != catalog_id or (epoch is not None and row[1] != epoch):
        raise ScopeChangedError("The public search snapshot changed.")


def _schema_exists(db: sqlite3.Connection) -> bool:
    rows = db.execute(
        "SELECT type, name, sql FROM sqlite_schema "
        "WHERE name = 'vector_cache_v1' COLLATE NOCASE "
        "OR tbl_name = 'vector_cache_v1' COLLATE NOCASE"
    ).fetchall()
    if not rows:
        return False
    expected = {
        ("table", "vector_cache_v1", _SCHEMA),
        ("index", "sqlite_autoindex_vector_cache_v1_1", None),
    }
    if set(rows) != expected:
        raise VectorStoreError("Incompatible SQLite vector store schema.")
    return True


def _active_input_matches(db: sqlite3.Connection, key: VectorKey) -> bool:
    row = db.execute(_ACTIVE_PASSAGE, (key.document_id, key.revision, key.position)).fetchone()
    return row is not None and (
        hashlib.sha256(row[0].encode("utf-8")).digest() == key.approved_input_digest
    )


def _read_vectors(db: sqlite3.Connection, keys: tuple[VectorKey, ...]) -> dict[VectorKey, Vector]:
    found = {}
    for key in keys:
        row = db.execute(
            f"SELECT {_FIELDS}, vector FROM vector_cache_v1 WHERE {_MATCH_KEY}", _key_values(key)
        ).fetchone()
        if row is None or not _active_input_matches(db, key):
            continue
        try:
            stored_key = VectorKey(*row[:-1])
            _validate_key(stored_key)
            payload = row[-1]
            if stored_key != key or type(payload) is not bytes:
                raise ValueError("Invalid stored key or payload.")
            vector = struct.unpack(f"<{key.dimensions}d", payload)
            validate_vector(vector, key.dimensions)
        except (ValueError, struct.error) as exc:
            raise VectorStoreError("Corrupt SQLite passage vector.") from exc
        found[key] = vector
    return found


class SQLiteVectorStore:
    """Use the catalog's short transaction scopes for all vector operations."""

    def __init__(
        self, transaction: Callable[[bool], AbstractContextManager[sqlite3.Connection]]
    ) -> None:
        self._catalog_transaction = transaction

    @contextmanager
    def _transaction(self, write: bool) -> Iterator[sqlite3.Connection]:
        try:
            with self._catalog_transaction(write) as db:
                yield db
        except sqlite3.DatabaseError as exc:
            raise VectorStoreError("SQLite passage vector operation failed.") from exc
        except CatalogError as exc:
            # The catalog normalizes SQLite errors, including BEGIN and commit failures.
            if isinstance(exc.__cause__, sqlite3.DatabaseError):
                raise VectorStoreError("SQLite passage vector operation failed.") from exc
            raise

    def lookup(
        self, version: CatalogVersion, keys: tuple[VectorKey, ...]
    ) -> Mapping[VectorKey, Vector]:
        requested = tuple(key for key in keys if key.catalog_id == version.incarnation)
        for key in requested:
            _validate_key(key)
        with self._transaction(False) as db:
            _check_version(db, version.incarnation, version.epoch)
            if _schema_exists(db):
                return _read_vectors(db, requested)
        # Recheck schema and version after acquiring the writer lock. Another
        # client may have initialized or filled it after our first read.
        with self._transaction(True) as db:
            _check_version(db, version.incarnation, version.epoch)
            if _schema_exists(db):
                return _read_vectors(db, requested)
            db.execute(_SCHEMA)
            return {}

    def publish(
        self, version: CatalogVersion, entries: Mapping[VectorKey, Vector], *, max_entries: int
    ) -> None:
        if type(max_entries) is not int or not 1 <= max_entries <= 10_000:
            raise ValueError("Vector capacity must be between 1 and 10000 entries.")
        if len(entries) > 1_000:
            raise ValueError("A publication may include at most 1000 passage vectors.")
        rows = []
        for key, vector in entries.items():
            _validate_key(key)
            validate_vector(vector, key.dimensions)
            rows.append((key, struct.pack(f"<{key.dimensions}d", *vector)))
        with self._transaction(True) as db:
            _check_version(db, version.incarnation, version.epoch)
            if not _schema_exists(db):
                db.execute(_SCHEMA)
            for key, _ in rows:
                if key.catalog_id != version.incarnation or not _active_input_matches(db, key):
                    raise ScopeChangedError("A passage vector no longer matches the active input.")
            published = db.execute(
                "SELECT COALESCE(MAX(published), 0) + 1 FROM vector_cache_v1"
            ).fetchone()[0]
            db.executemany(
                f"INSERT INTO vector_cache_v1 ({_FIELDS}, vector, published) "
                f"VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT ({_FIELDS}) DO UPDATE "
                "SET vector = excluded.vector, published = excluded.published",
                ((*_key_values(key), payload, published) for key, payload in rows),
            )
            db.execute(
                """
                DELETE FROM vector_cache_v1 AS v WHERE v.catalog_id <> ? OR NOT EXISTS (
                    SELECT 1 FROM heads AS h JOIN passages AS p ON p.content_id = h.content_id
                    WHERE h.document_id = v.document_id AND h.revision = v.revision
                    AND p.position = v.position
                )
                """,
                (version.incarnation,),
            )
            db.execute(
                "DELETE FROM vector_cache_v1 WHERE rowid IN ("
                "SELECT rowid FROM vector_cache_v1 ORDER BY published DESC, rowid DESC "
                "LIMIT -1 OFFSET ?)",
                (max_entries,),
            )

    def purge(self, catalog_id: str) -> int:
        with self._transaction(True) as db:
            _check_version(db, catalog_id)
            if not _schema_exists(db):
                db.execute(_SCHEMA)
            return db.execute("DELETE FROM vector_cache_v1").rowcount
