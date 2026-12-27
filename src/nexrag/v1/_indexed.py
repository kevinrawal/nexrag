"""Single-host public SQLite exact dense generations. See indexed_storage.md."""

import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import uuid4

from ._catalog import Catalog
from ._index_types import REGION_SCHEMA, IndexSnapshot, IndexUnavailable, Region, SQLiteIndexProfile
from ._local import _MAX_QUERY_CHARS, _require_text
from .contracts import CapabilityError, CatalogError, Evidence, RetrievalResult
from .hybrid import Encoder, Identity, RankedResult, _unit

__all__ = ["IndexSnapshot", "IndexUnavailable", "Region", "SQLiteIndex", "SQLiteIndexProfile"]

_SCHEMA = """CREATE TABLE IF NOT EXISTS dense_index (
    slot INTEGER PRIMARY KEY CHECK(slot=1), fence TEXT, generation TEXT,
    epoch INTEGER, profile TEXT, members BLOB, checksum BLOB
)"""
_ROWS = """SELECT h.document_id,h.revision,p.position,r.region,h.source,p.body,
                  p.page,p.start_offset,p.end_offset
           FROM heads h JOIN passages p ON p.content_id=h.content_id
           LEFT JOIN index_regions r ON r.document_id=h.document_id"""
_ORDER = " ORDER BY h.document_id,h.revision,p.position"
_MATCH = " WHERE h.document_id=? AND h.revision=? AND p.position=?"
_FILE = re.compile(r"[0-9a-f]{32}\.f32")


def _checkpoint(point: str) -> None:
    """Fault-injection and timing seam."""


def _numpy() -> ModuleType:
    try:
        return import_module("numpy")
    except ImportError as exc:
        raise CapabilityError("Install nexrag[indexed] for dense indexing.") from exc


class _EncoderFailure(Exception):
    """Keep caller I/O failures distinct from index storage failures."""


def _encode(encoder: Encoder, profile: SQLiteIndexProfile, text: str) -> tuple[float, ...]:
    if encoder.revision != profile.revision:
        raise ValueError("Encoder revision must match the index profile.")
    try:
        vector = encoder.encode(text)
    except (OSError, sqlite3.Error, CatalogError) as exc:
        raise _EncoderFailure from exc
    if encoder.revision != profile.revision:
        raise ValueError("Encoder revision changed.")
    if type(vector) is not tuple or len(vector) != profile.dimensions:
        raise ValueError("Encoder dimensions must match the index profile.")
    try:
        return _unit(vector)
    except OverflowError as exc:
        raise ValueError("Vector components must be finite numbers.") from exc


def _digest(row: tuple[Any, ...]) -> bytes:
    return hashlib.sha256(json.dumps(row, ensure_ascii=False).encode()).digest()


@dataclass(frozen=True, slots=True)
class _Occurrence:
    identity: Identity
    digest: bytes


@dataclass(frozen=True, slots=True)
class _Verified:
    generation: str
    membership: bytes
    checksum: bytes
    stamp: tuple[int, int, int]
    members: tuple[_Occurrence, ...]
    regions: Any
    vectors: Any


def _stamp(path: Path) -> tuple[int, int, int]:
    info = path.stat()
    return info.st_ino, info.st_size, info.st_mtime_ns


@contextmanager
def _available() -> Iterator[None]:
    try:
        yield
    except _EncoderFailure as exc:
        assert exc.__cause__ is not None
        raise exc.__cause__ from None
    except IndexUnavailable:
        raise
    except (OSError, sqlite3.Error, CatalogError) as exc:
        raise IndexUnavailable("Index storage unavailable or busy.") from exc


class SQLiteIndex:
    def __init__(self, catalog: Catalog, profile: SQLiteIndexProfile) -> None:
        if catalog.binding is not None:
            raise CapabilityError("Indexing requires a public SQLite catalog.")
        if type(profile) is not SQLiteIndexProfile:
            raise CapabilityError("Supply a SQLite index profile.")
        self._catalog = catalog
        self._profile = profile
        self._key = json.dumps(
            ["cosine-f32-le-v1", profile.encoder_id, profile.revision, profile.dimensions]
        )
        self._root = catalog._path.with_name(catalog._path.name + ".nexrag-index")
        self._cache: _Verified | None = None

    @contextmanager
    def _pin(self, *, exclusive: bool = False) -> Iterator[None]:
        # A rollback-journal lock spans multiple catalog transactions. Process
        # exit releases it even after an interrupted build or read.
        with _available():
            self._root.mkdir(exist_ok=True)
            with closing(
                sqlite3.connect(self._root / "pins.db", timeout=0 if exclusive else 5)
            ) as db:
                if db.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
                    raise IndexUnavailable("Index pins require rollback journaling.")
                db.execute("BEGIN EXCLUSIVE" if exclusive else "BEGIN")
                db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()
                yield

    def _membership(self, db: sqlite3.Connection, generation: str) -> Any:
        version = self._catalog._exact_version(db)
        return hashlib.sha256(_digest((version.incarnation, version.epoch, self._key, generation)))

    def build(self, encoder: Encoder) -> IndexSnapshot:
        np = _numpy()
        if encoder.revision != self._profile.revision:
            raise ValueError("Encoder revision must match the index profile.")
        generation = uuid4().hex
        with self._pin():
            with self._catalog._transaction(write=True) as db:
                db.execute(REGION_SCHEMA)
                db.execute(_SCHEMA)
                db.execute(
                    "INSERT INTO dense_index(slot,fence) VALUES(1,?) ON CONFLICT(slot) DO UPDATE SET fence=excluded.fence",
                    (generation,),
                )
                version = self._catalog._exact_version(db)
            with self._catalog._transaction() as db:
                if self._catalog._exact_version(db) != version:
                    raise IndexUnavailable("Catalog changed before staging.")
                membership = self._membership(db, generation)
                rows = list(db.execute(_ROWS + _ORDER))
            path = self._root / (generation + ".f32")
            vectors = hashlib.sha256()
            with path.open("xb") as staged:
                for i, row in enumerate(rows):
                    membership.update(_digest(row))
                    data = np.asarray(
                        _encode(encoder, self._profile, row[5]), dtype="<f4"
                    ).tobytes()
                    staged.write(data)
                    vectors.update(data)
                    if i == 0:
                        _checkpoint("staging")
                staged.flush()
                os.fsync(staged.fileno())
            _checkpoint("staged")
            # All linear work is outside BEGIN IMMEDIATE. Managed writes
            # advance the epoch atomically, including region-only changes.
            stamp = _stamp(path)
            with path.open("rb") as source:
                if hashlib.file_digest(source, "sha256").digest() != vectors.digest():
                    raise IndexUnavailable("Generation failed readback.")
            with self._catalog._transaction() as db:
                expected = self._membership(db, generation)
                for row in db.execute(_ROWS + _ORDER):
                    expected.update(_digest(row))
                if expected.digest() != membership.digest():
                    raise IndexUnavailable("Index membership changed.")
            if encoder.revision != self._profile.revision:
                raise ValueError("Encoder revision changed.")
            _checkpoint("validated")
            with self._catalog._transaction(write=True) as db:
                _checkpoint("locked")
                if self._catalog._exact_version(db) != version or _stamp(path) != stamp:
                    raise IndexUnavailable("Generation changed before publication.")
                changed = db.execute(
                    """UPDATE dense_index SET generation=?,epoch=?,profile=?,members=?,checksum=? WHERE fence=?""",
                    (
                        generation,
                        version.epoch,
                        self._key,
                        membership.digest(),
                        vectors.digest(),
                        generation,
                    ),
                )
                if changed.rowcount != 1:
                    raise IndexUnavailable("A newer builder superseded this generation.")
                _checkpoint("publishing")
            _checkpoint("published")
            return IndexSnapshot(version, generation, len(rows), self._profile)

    def _manifest(self, db: sqlite3.Connection) -> tuple[str, bytes, bytes]:
        row = db.execute(
            """SELECT generation,members,checksum FROM dense_index
                WHERE epoch=(SELECT epoch FROM meta) AND profile=?""",
            (self._key,),
        ).fetchone()
        if not row or not isinstance(row[0], str) or not _FILE.fullmatch(row[0] + ".f32"):
            raise IndexUnavailable("Build a generation for the current catalog and profile.")
        return row[0], row[1], row[2]

    def _load(self, db: sqlite3.Connection, np: ModuleType) -> _Verified:
        generation, expected, checksum = self._manifest(db)
        path = self._root / (generation + ".f32")
        stamp = _stamp(path)
        cached = self._cache
        if cached and (cached.generation, cached.membership, cached.checksum, cached.stamp) == (
            generation,
            expected,
            checksum,
            stamp,
        ):
            return cached
        membership = self._membership(db, generation)
        members = []
        regions = []
        for row in db.execute(_ROWS + _ORDER):
            digest = _digest(row)
            membership.update(digest)
            members.append(_Occurrence((row[0], row[1], row[2]), digest))
            regions.append(row[3] if row[3] is not None else -1)
        dimensions = self._profile.dimensions
        if membership.digest() != expected or stamp[1] != len(members) * dimensions * 4:
            raise IndexUnavailable("Incompatible index membership or dimensions.")
        data = path.read_bytes()
        if hashlib.sha256(data).digest() != checksum:
            raise IndexUnavailable("Corrupt generation.")
        vectors = np.frombuffer(data, dtype="<f4").reshape(len(members), dimensions)
        verified = _Verified(
            generation,
            expected,
            checksum,
            stamp,
            tuple(members),
            np.array(regions, dtype=np.int64),
            vectors,
        )
        self._cache = verified
        return verified

    def search(
        self, query: str, *, encoder: Encoder, region: Region | None = None, top_k: int = 5
    ) -> RankedResult:
        _require_text(query, "query", _MAX_QUERY_CHARS)
        if type(top_k) is not int or not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100.")
        if region is not None and type(region) is not Region:
            raise ValueError("Use Region for integer equality or None for all passages.")
        np = _numpy()
        with self._pin():
            with self._catalog._transaction() as db:
                index = self._load(db, np)
            eligible = (
                np.arange(len(index.members))
                if region is None
                else np.flatnonzero(index.regions == region.value)
            )
            winners: list[tuple[int, float]] = []
            if len(eligible):
                query_vector = np.asarray(_encode(encoder, self._profile, query), dtype="<f4")
                if eligible[-1] - eligible[0] + 1 == len(eligible):
                    vectors = index.vectors[eligible[0] : eligible[-1] + 1]
                else:
                    vectors = index.vectors[eligible]
                scores = np.einsum("ij,j->i", vectors, query_vector)
                # SQL occurrence order and stable sorting retain every boundary tie.
                contenders = np.arange(len(scores))
                if len(scores) > top_k:
                    cutoff = np.partition(scores, -top_k)[-top_k]
                    contenders = np.flatnonzero(scores >= cutoff)
                order = np.argsort(-scores[contenders], kind="stable")[:top_k]
                winners = [(int(eligible[i]), float(scores[i])) for i in contenders[order]]
            _checkpoint("ranked")
            if encoder.revision != self._profile.revision:
                raise ValueError("Encoder revision must match the index profile.")
            with self._catalog._transaction(write=True) as db:
                if (
                    self._manifest(db) != (index.generation, index.membership, index.checksum)
                    or _stamp(self._root / (index.generation + ".f32")) != index.stamp
                ):
                    raise IndexUnavailable("Generation changed during ranking.")
                evidence = []
                for i, score in winners:
                    member = index.members[i]
                    row = db.execute(_ROWS + _MATCH, member.identity).fetchone()
                    if not row or _digest(row) != member.digest:
                        raise IndexUnavailable("Evidence changed during ranking.")
                    doc, rev, pos, _, source, text, page, start, end = row
                    evidence.append(Evidence(doc, rev, source, text, pos, score, page, start, end))
                result = RetrievalResult(tuple(evidence), uuid4().hex)
                return RankedResult(
                    result, tuple((None, i + 1) for i in range(len(evidence))), top_k
                )

    def cleanup(self) -> bool:
        try:
            with self._pin(exclusive=True), self._catalog._transaction() as db:
                if not db.execute(
                    "SELECT 1 FROM sqlite_schema WHERE name='dense_index'"
                ).fetchone():
                    return True
                row = db.execute("SELECT generation FROM dense_index").fetchone()
                for path in self._root.glob("*.f32"):
                    if _FILE.fullmatch(path.name) and (not row or path.stem != row[0]):
                        path.unlink()
                return True
        except IndexUnavailable as exc:
            if getattr(exc.__cause__, "sqlite_errorcode", None) == sqlite3.SQLITE_BUSY:
                return False
            raise

    def reset_after_restore(self) -> None:
        """Offline only. Forget any restored pointer and fence before workers restart."""
        with self._pin(exclusive=True), self._catalog._transaction(write=True) as db:
            db.execute(_SCHEMA)
            db.execute("DELETE FROM dense_index")
            self._cache = None
