"""Exercise cross-process publication, crashes, pins, edits and deletions."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from nexrag.v1 import _indexed
from nexrag.v1._catalog import Catalog
from nexrag.v1._indexed import IndexUnavailable, SQLiteIndex

from .indexed_storage import PROFILE, FixtureEncoder


def worker(path: Path, action: str) -> None:
    catalog = Catalog(path)
    index = SQLiteIndex(catalog, PROFILE)
    item = catalog.receipt("edit") or catalog.receipt("initial")
    assert item and item.active_revision
    if action == "delete":
        catalog.delete(
            item.document_id, expected_revision=item.active_revision, operation_key="delete"
        )
    elif action == "edit":
        catalog.update(
            item.document_id, "new", expected_revision=item.active_revision, operation_key="edit"
        )
    else:

        def crash(point: str) -> None:
            if point == action:
                os._exit(17)

        _indexed._checkpoint = crash
    assert not index.cleanup() if action in ("edit", "delete") else index.cleanup()
    index.build(FixtureEncoder())


def demo(root: Path) -> None:
    path = root / "store.db"
    catalog = Catalog(path, create=True)
    catalog.ingest("old", operation_key="initial")
    index = SQLiteIndex(catalog, PROFILE)
    encoder = FixtureEncoder()

    def run(action: str, expected: int = 0) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "engineering.qualification.indexed_storage_demo",
                str(path),
                action,
            ]
        )
        assert result.returncode == expected

    def read() -> list[str] | None:
        try:
            return [row.text for row in index.search("old", encoder=encoder).result.evidence]
        except IndexUnavailable:
            return None

    index.build(encoder)
    assert read() == ["old"]
    run("publishing", 17)
    assert read() == ["old"]
    for action in ("edit", "delete"):

        def change(point: str, operation: str = action) -> None:
            if point == "ranked":
                run(operation)

        _indexed._checkpoint = change
        assert read() is None
        _indexed._checkpoint = lambda _: None
        assert read() == (["new"] if action == "edit" else [])
        assert index.cleanup()
        print(action, "race rejected, fresh read verified")
    catalog.ingest("recovered", operation_key="recover")
    for phase in ("staging", "publishing"):
        run(phase, 17)
        assert read() is None
    run("build")
    assert read() == ["recovered"]
    print("crashes rejected, process pins released, rebuilt")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(Path(sys.argv[1]), sys.argv[2])
    else:
        with TemporaryDirectory() as directory:
            demo(Path(directory))
