"""Run with python -m engineering.qualification.publication_demo."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from . import publication as index


def writer(root: Path, action: str) -> None:
    if action == "replace":
        index.replace(root, 1, 2, 3, ["new"])
    if action == "delete":
        index.replace(root, 1, 3, 3, [])

    def crash(point: str) -> None:
        if action == point:
            os._exit(42)  # Skip even SQLite and file context manager exits.

    index.publish(root, checkpoint=crash)
    if action in {"replace", "delete"} and index.collect(root):
        raise AssertionError("collector ignored a reader")


def demo(root: Path) -> None:
    root = root.resolve()

    def run(action: str, code: int = 0) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "engineering.qualification.publication_demo", str(root), action],
            cwd=Path(__file__).resolve().parents[2],
            timeout=30,
        )
        if result.returncode != code:
            raise AssertionError((action, result.returncode))

    def check(expected: list[str] | None, race: str = "") -> None:
        delivered: list[list[str]] = []
        try:
            index.read(root, delivered.append, before_handoff=lambda: run(race) if race else None)
        except index.Unavailable:
            if expected is not None or delivered:
                raise
            print(race or "restart", "unavailable, zero deliveries")
            return
        if expected is None or delivered != [expected]:
            raise AssertionError(delivered)
        print("reader received", expected)

    index.create(root)
    index.replace(root, 1, 1, 0, ["old"])
    run("build")
    check(["old"])
    (original,) = root.glob("generation-*.idx")
    run("publishing", 42)
    if not index.collect(root) or not original.exists():
        raise AssertionError("lost committed manifest after writer death")
    check(["old"])
    for action, expected in [("replace", ["new"]), ("delete", [])]:
        (old,) = root.glob("generation-*.idx")
        check(None, action)
        if not old.exists() or not index.collect(root) or old.exists():
            raise AssertionError("incorrect pin lifetime")
        check(expected)

    for revision, point in enumerate(("staging", "publishing"), start=4):
        index.replace(root, 1, revision, 3, [point])
        run(point, 42)
        print("writer exited during", point)
        check(None)
        run("rebuild")
        check([point])
        if not index.collect(root) or len(list(root.glob("generation-*.idx"))) != 1:
            raise AssertionError("orphan survived restart")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with TemporaryDirectory() as directory:
            demo(Path(directory))
    else:
        writer(Path(sys.argv[1]), sys.argv[2])
