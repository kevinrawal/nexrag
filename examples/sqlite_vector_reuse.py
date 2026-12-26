"""Demonstrate passage vector reuse using an offline encoder and a local catalog."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from nexrag import NexRAG, SQLiteVectorProfile

QUERY = "signal"
PROFILE = SQLiteVectorProfile("examples/timetable", "v1", dimensions=2)
PASSAGES = 1_000


class CountingEncoder:
    revision = PROFILE.revision

    def __init__(self) -> None:
        self.calls: list[str] = []

    def encode(self, text: str) -> tuple[float, ...]:
        self.calls.append(text)
        return (1.0, 0.0) if text.startswith(QUERY) else (0.0, 1.0)


def check_restart(database: Path) -> None:
    encoder = CountingEncoder()
    with NexRAG(database=database, vector_profile=PROFILE) as client:
        client.search_exact(QUERY, encoder=encoder)
    assert encoder.calls == [QUERY]
    print(f"New process: {len(encoder.calls):,} encoder call", flush=True)


def run(database: Path) -> None:
    encoder = CountingEncoder()
    with (
        NexRAG(database=database) as writer,
        NexRAG(database=database, vector_profile=PROFILE) as reader,
    ):
        first = writer.ingest("signal original", operation_key="first")
        second = writer.ingest("waypoint removable", operation_key="second")
        for index in range(2, PASSAGES):
            term = "signal" if index % 2 else "waypoint"
            writer.ingest(f"{term} timetable entry {index}", operation_key=f"entry-{index}")

        cold = reader.search_exact(QUERY, encoder=encoder)
        assert len(encoder.calls) == PASSAGES + 1
        print(f"Cold: {len(encoder.calls):,} encoder calls", flush=True)

        encoder.calls.clear()
        warm = reader.search_exact(QUERY, encoder=encoder)
        assert warm.result.evidence == cold.result.evidence
        assert warm.branch_ranks == cold.branch_ranks
        assert encoder.calls == [QUERY]
        print(f"Warm: {len(encoder.calls):,} encoder call", flush=True)

        subprocess.run([sys.executable, str(Path(__file__).resolve()), str(database)], check=True)

        assert first.active_revision is not None and second.active_revision is not None
        replacement = writer.update(
            first.document_id,
            "signal updated",
            expected_revision=first.active_revision,
            operation_key="replace",
        )
        encoder.calls.clear()
        reader.search_exact(QUERY, encoder=encoder)
        assert encoder.calls == ["signal updated", QUERY]
        print(f"One replacement: {len(encoder.calls):,} encoder calls")

        writer.delete(
            second.document_id, expected_revision=second.active_revision, operation_key="delete"
        )
        encoder.calls.clear()
        changed = reader.search_exact(
            QUERY,
            encoder=encoder,
            document_ids=frozenset({first.document_id, second.document_id}),
        )
        assert [item.revision for item in changed.result.evidence] == [replacement.active_revision]
        assert encoder.calls == [QUERY]
        print("Deleted passage is absent.")

        encoder.calls.clear()
        reader.search_exact(QUERY, strategy="lexical", encoder=encoder)
        assert not encoder.calls
        print("Lexical: 0 encoder calls")
        print(f"Purged: {reader.purge_vectors():,} vector rows")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        check_restart(Path(sys.argv[1]))
    else:
        with TemporaryDirectory() as folder:
            run(Path(folder) / "timetable.sqlite")
