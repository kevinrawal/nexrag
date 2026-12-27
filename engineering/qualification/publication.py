"""Private #132 protocol fixture. Use only in a dedicated temporary directory."""

import hashlib
import json
import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

PROFILE = "public/fixture/schema1/hash-r1/256bit/equality/region-v1"


class Unavailable(Exception):
    """No validated generation for the requested snapshot."""


@contextmanager
def transaction(
    root: Path, *, write: bool = False, database: str = "fixture.db"
) -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(root / database)) as db, db:
        try:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if not write:
                # BEGIN is deferred. Force a shared lock before handing out the connection.
                db.execute("SELECT * FROM sqlite_master LIMIT 1").fetchone()
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise Unavailable("database busy") from exc
            raise
        yield db


def init_pins(root: Path) -> None:
    # A separate rollback-journal DB gives us shared pins that die with the process.
    with closing(sqlite3.connect(root / "pins.db")) as pins:
        pins.execute("CREATE TABLE IF NOT EXISTS pins(dummy)")


def create(root: Path) -> None:
    init_pins(root)
    with transaction(root, write=True) as db:
        db.execute("CREATE TABLE state(store TEXT, epoch INTEGER, fence TEXT, manifest TEXT)")
        db.execute("INSERT INTO state VALUES (?, 0, NULL, NULL)", (uuid4().hex,))
        db.execute(
            "CREATE TABLE passages(doc INTEGER, rev INTEGER, pos INTEGER, region INTEGER, "
            "body TEXT, PRIMARY KEY(doc, pos))"
        )


def restored(root: Path) -> None:
    """Run offline after restoring fixture.db, before restarting workers."""
    init_pins(root)
    with transaction(root, write=True) as db:
        db.execute("UPDATE state SET store=?, fence=NULL, manifest=NULL", (uuid4().hex,))


def replace(root: Path, doc: int, revision: int, region: int, passages: list[str]) -> None:
    """Replace all occurrences for one document. An empty list deletes it."""
    with transaction(root, write=True) as db:
        db.execute("DELETE FROM passages WHERE doc=?", (doc,))
        db.executemany(
            "INSERT INTO passages VALUES (?, ?, ?, ?, ?)",
            [(doc, revision, i, region, text) for i, text in enumerate(passages)],
        )
        db.execute("UPDATE state SET epoch=epoch+1, manifest=NULL")


@contextmanager
def pin(root: Path) -> Iterator[None]:
    with transaction(root, database="pins.db"):
        yield


def collect(root: Path) -> bool:
    """Defer the entire sweep while any reader or builder holds a pin."""
    with closing(sqlite3.connect(root / "pins.db", timeout=0)) as pins, pins:
        try:
            pins.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                return False
            raise
        with transaction(root) as db:
            (manifest,) = db.execute("SELECT manifest FROM state").fetchone()
        for path in root.glob("generation-*.idx"):
            if path.name != f"generation-{manifest}.idx":
                path.unlink()
        return True


def snapshot(db: sqlite3.Connection, profile: str) -> bytes:
    store, epoch = db.execute("SELECT store, epoch FROM state").fetchone()
    members = [
        (doc, rev, pos, region, hashlib.sha256(body.encode()).hexdigest())
        for doc, rev, pos, region, body in db.execute("SELECT * FROM passages ORDER BY doc, pos")
    ]
    return json.dumps([store, epoch, profile, members], separators=(",", ":")).encode()


def publish(
    root: Path, profile: str = PROFILE, *, checkpoint: Callable[[str], None] = lambda _: None
) -> Path:
    """Each new builder supersedes any unfinished writer, even at the same epoch."""
    generation = uuid4().hex
    path = root / f"generation-{generation}.idx"
    with pin(root):
        with transaction(root, write=True) as db:
            db.execute("UPDATE state SET fence=?", (generation,))
            expected = snapshot(db, profile)
        # No rename required. Nothing can discover the file through SQLite until commit.
        with path.open("xb") as staged:
            staged.write(expected[:1])
            staged.flush()
            checkpoint("staging")
            staged.write(expected[1:])
            staged.flush()
            os.fsync(staged.fileno())
        checkpoint("staged")
        with transaction(root, write=True) as db:
            (fence,) = db.execute("SELECT fence FROM state").fetchone()
            if fence != generation or snapshot(db, profile) != expected:
                raise Unavailable("superseded snapshot or writer")
            if path.read_bytes() != expected:
                raise Unavailable("failed readback")
            db.execute("UPDATE state SET manifest=?", (generation,))
            checkpoint("publishing")
    return path


def read(
    root: Path,
    deliver: Callable[[list[str]], None],
    profile: str = PROFILE,
    *,
    filters: dict[str, int] | None = None,
    before_handoff: Callable[[], None] = lambda: None,
) -> None:
    """Enumerate eligible members in occurrence order. No similarity ranking."""
    if filters is None:
        filters = {}
    if set(filters) - {"region"} or ("region" in filters and type(filters["region"]) is not int):
        raise ValueError("only integer region equality is supported")
    with pin(root):
        with transaction(root) as db:
            (generation,) = db.execute("SELECT manifest FROM state").fetchone()
            if not generation:
                raise Unavailable("unpublished")
            expected = snapshot(db, profile)
        try:
            data = (root / f"generation-{generation}.idx").read_bytes()
        except OSError as exc:
            raise Unavailable("missing or unreadable generation") from exc
        if data != expected:
            raise Unavailable("incompatible or damaged generation")
        members = json.loads(data)[3]
        candidates = [
            (doc, rev, pos)
            for doc, rev, pos, region, _ in members
            if filters.get("region", region) == region
        ]
        before_handoff()
        # No writer can retire a passage between validation and synchronous delivery.
        with transaction(root, write=True) as db:
            (current,) = db.execute("SELECT manifest FROM state").fetchone()
            if current != generation or snapshot(db, profile) != expected:
                raise Unavailable("generation changed")
            deliver(
                [
                    db.execute(
                        "SELECT body FROM passages WHERE doc=? AND rev=? AND pos=?", key
                    ).fetchone()[0]
                    for key in candidates
                ]
            )
