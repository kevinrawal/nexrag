"""Measure retained Python allocations and local file sizes during a small edit workload."""

import gc
import sqlite3
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory

from nexrag.v1 import NexRAG


def report(directory: Path, phase: str) -> None:
    gc.collect()
    current, peak = tracemalloc.get_traced_memory()
    disk = sum(p.stat().st_size for p in directory.iterdir())
    print(f"{phase}: traced={current}, peak={peak}, disk={disk} bytes")


def measure(directory: Path) -> None:
    print(f"SQLite {sqlite3.sqlite_version}")
    with NexRAG(database=directory / "data.sqlite") as engine:
        engine.ingest("warmup", operation_key="warmup")
        tracemalloc.start()
        latest = engine.ingest("Paris " * 8192, operation_key="create")
        report(directory, "create")
        for i in range(100):
            assert latest.active_revision
            latest = engine.update(
                latest.document_id,
                ("Paris " if i % 2 else "Oslo  ") * 8192,
                expected_revision=latest.active_revision,
                operation_key=f"edit-{i}",
            )
        report(directory, "100 edits")
        assert latest.active_revision
        engine.delete(
            latest.document_id, expected_revision=latest.active_revision, operation_key="delete"
        )
        assert not engine.retrieve("Paris Oslo").evidence
        report(directory, "delete")
    report(directory, "close")
    tracemalloc.stop()


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        measure(Path(folder))
