"""Offline checks for the private #132 fixture."""

import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from engineering.qualification import publication

    publication.create(tmp_path)
    publication.replace(tmp_path, 1, 1, 3, ["a", "a"])
    return publication


def test_demo(index: ModuleType, tmp_path: Path) -> None:
    from engineering.qualification.publication_demo import demo

    root = tmp_path / "demo"
    root.mkdir()
    demo(root)


def test_profile_and_region(index: ModuleType, tmp_path: Path) -> None:
    index.replace(tmp_path, 2, 1, 0, ["b"])
    index.publish(tmp_path)
    results = []
    index.read(tmp_path, results.append, filters={"region": 3})
    index.read(tmp_path, results.append, filters={"region": 8})
    with pytest.raises(index.Unavailable):
        index.read(tmp_path, results.append, profile="encoder-r2")
    for filters in [{"owner": 1}, {"region": True}, {"region": [3]}]:
        with pytest.raises(ValueError):
            index.read(tmp_path, results.append, filters=filters)
    assert results == [["a", "a"], []]


@pytest.mark.parametrize("damage", ["missing", "corrupt", "membership"])
def test_no_fallback(index: ModuleType, tmp_path: Path, damage: str) -> None:
    old = index.publish(tmp_path)
    current = index.publish(tmp_path)
    if damage == "missing":
        current.unlink()
    elif damage == "corrupt":
        current.write_bytes(b"[]")
    else:
        # Simulate an inconsistent restore with equal count, epoch, text and store.
        with index.transaction(tmp_path, write=True) as db:
            db.execute("UPDATE passages SET pos=2 WHERE pos=1")
    results = []
    with pytest.raises(index.Unavailable):
        index.read(tmp_path, results.append)
    assert old.exists()
    index.publish(tmp_path)
    index.read(tmp_path, results.append)
    assert results == [["a", "a"]]
    assert index.collect(tmp_path)
    assert not old.exists() and not current.exists()


@pytest.mark.parametrize("fresh", [True, False])
def test_restore(index: ModuleType, tmp_path: Path, fresh: bool) -> None:
    old = index.publish(tmp_path)
    backup = tmp_path / "backup"
    shutil.copyfile(tmp_path / "fixture.db", backup)
    index.replace(tmp_path, 1, 2, 0, ["later"])
    index.publish(tmp_path)
    if fresh:
        tmp_path = tmp_path / "restored"
        tmp_path.mkdir()
    shutil.copyfile(backup, tmp_path / "fixture.db")
    index.restored(tmp_path)
    results = []
    with pytest.raises(index.Unavailable):
        index.read(tmp_path, results.append)
    current = index.publish(tmp_path)
    index.read(tmp_path, results.append)
    current.write_bytes(old.read_bytes())
    with pytest.raises(index.Unavailable):
        index.read(tmp_path, results.append)
    assert results == [["a", "a"]]


@pytest.mark.parametrize("race", ["epoch", "fence", "readback"])
def test_publish_guard(index: ModuleType, tmp_path: Path, race: str) -> None:
    def interrupt(point: str) -> None:
        if point != "staged":
            return
        assert not index.collect(tmp_path)
        if race == "epoch":
            index.replace(tmp_path, 1, 2, 0, ["b", "b"])
        elif race == "fence":
            index.publish(tmp_path, profile="winner")
        else:
            (staged,) = tmp_path.glob("generation-*.idx")
            staged.write_bytes(b"")

    with pytest.raises(index.Unavailable):
        index.publish(tmp_path, checkpoint=interrupt)
    results = []
    with pytest.raises(index.Unavailable):
        index.read(tmp_path, results.append)
    if race == "fence":
        index.read(tmp_path, results.append, profile="winner")
        assert results == [["a", "a"]]
    else:
        assert not results


def test_delivery_holds_writer_lock(index: ModuleType, tmp_path: Path) -> None:
    index.publish(tmp_path)
    deliveries = []

    def deliver(results: list[str]) -> None:
        with closing(sqlite3.connect(tmp_path / "fixture.db", timeout=0)) as writer:
            with pytest.raises(sqlite3.OperationalError) as caught:
                writer.execute("BEGIN IMMEDIATE")
            assert caught.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
        deliveries.append(results)

    index.read(tmp_path, deliver)
    assert deliveries == [["a", "a"]]


@pytest.mark.parametrize(
    "database,mode",
    [("pins.db", "EXCLUSIVE"), ("fixture.db", "EXCLUSIVE"), ("fixture.db", "IMMEDIATE")],
)
def test_busy_reader(
    index: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, database: str, mode: str
) -> None:
    index.publish(tmp_path)
    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda path: connect(path, timeout=0))
    with closing(connect(tmp_path / database)) as writer:
        writer.execute(f"BEGIN {mode}")
        with pytest.raises(index.Unavailable, match="busy"):
            index.read(tmp_path, lambda _: pytest.fail("unexpected delivery"))
