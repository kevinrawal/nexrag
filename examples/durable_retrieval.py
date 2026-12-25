"""Demonstrate a lost write acknowledgement and two readers on the same host."""

import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from nexrag.v1 import NexRAG, _catalog


def interrupt_writer(path: Path, document: str, revision: str, point: str) -> None:
    # Test instrumentation only. An application uses the public API below.
    def crash(checkpoint: str) -> None:
        if checkpoint == point:
            os._exit(71)

    _catalog._checkpoint = crash
    with NexRAG(database=path) as writer:
        writer.update(document, "Berlin", expected_revision=revision, operation_key="edit-1")


def demo(path: Path) -> None:
    with NexRAG(database=path) as first, NexRAG(database=path) as second:
        created = first.ingest("Paris", operation_key="create-1")
        revision = created.active_revision
        assert revision is not None
        readers = (first, second)
        for point, city in [("before_commit", "Paris"), ("after_commit", "Berlin")]:
            writer = multiprocessing.get_context("spawn").Process(
                target=interrupt_writer,
                args=(path, created.document_id, revision, point),
            )
            writer.start()
            writer.join(30)
            if writer.is_alive():
                writer.kill()
                writer.join()
            if writer.exitcode != 71:
                raise RuntimeError("Writer did not reach the requested checkpoint.")
            results = [reader.retrieve("Paris Berlin").evidence for reader in readers]
            assert all(len(rows) == 1 and rows[0].text == city for rows in results)
            assert (second.receipt("edit-1") is None) == (point == "before_commit")
            print(f"Writer stopped {point.replace('_', ' ')}. Both readers see {city}.")

    with NexRAG(database=path) as reopened:
        saved = reopened.receipt("edit-1")
        replay = reopened.update(
            created.document_id, "Berlin", expected_revision=revision, operation_key="edit-1"
        )
        assert saved == replay and replay.active_revision is not None
        print("Retry returned the original receipt.")
        reopened.delete(
            created.document_id, expected_revision=replay.active_revision, operation_key="delete-1"
        )

    with NexRAG(database=path) as final:
        assert final.ingest("Paris", operation_key="create-1") == created
        print(
            "After deletion and replay of the original create:",
            final.retrieve("Paris Berlin").status,
        )


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        demo(Path(folder) / "guide.sqlite")
