"""Exercise indexed retrieval and recover from an interrupted build using an installed wheel."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from nexrag import AsyncNexRAG, IndexUnavailable, NexRAG, Region, SQLiteIndexProfile
from nexrag.v1.hybrid import RankedResult

PROFILE = SQLiteIndexProfile("examples/timetable", "v1", dimensions=2)
HILL = Region(4)
QUERY = "tram"
INTERRUPTED = 73


class TimetableEncoder:
    revision = PROFILE.revision

    def encode(self, text: str) -> tuple[float, ...]:
        return (1.0, 0.0) if "tram" in text.lower() else (0.0, 1.0)


class InterruptedEncoder(TimetableEncoder):
    def __init__(self) -> None:
        self.started = False

    def encode(self, text: str) -> tuple[float, ...]:
        if self.started:
            os._exit(INTERRUPTED)
        self.started = True
        return super().encode(text)


def ordered(result: RankedResult) -> str:
    return json.dumps(
        {
            "evidence": [asdict(item) for item in result.result.evidence],
            "ranks": result.branch_ranks,
        }
    )


def run_child(command: str, catalog: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(Path(__file__).resolve()), command, str(catalog)],
        cwd=catalog.parent,
        text=True,
        capture_output=True,
        check=False,
    )


def unavailable(reader: NexRAG) -> None:
    try:
        reader.search_indexed(QUERY, encoder=TimetableEncoder(), region=HILL)
    except IndexUnavailable:
        return
    raise AssertionError("dense search delivered evidence without a current generation")


async def reopen(catalog: Path) -> None:
    async with AsyncNexRAG(database=catalog, index_profile=PROFILE) as client:
        result = await client.search_indexed(QUERY, encoder=TimetableEncoder(), region=HILL)
    print(ordered(result))


def demo(catalog: Path) -> None:
    encoder = TimetableEncoder()
    with (
        NexRAG(database=catalog, index_profile=PROFILE) as reader,
        NexRAG(database=catalog) as writer,
    ):
        tram = reader.ingest("Hill tram timetable", region=HILL, operation_key="hill")
        river = reader.ingest("River tram timetable", region=Region(1), operation_key="river")
        assert tram.active_revision is not None and river.active_revision is not None
        unavailable(reader)
        assert reader.search_indexed(QUERY, strategy="lexical").result.status == "ok"

        first = reader.build_index(encoder)
        hit = reader.search_indexed(QUERY, encoder=encoder, region=HILL)
        assert first.count == 2
        assert [e.document_id for e in hit.result.evidence] == [tram.document_id]
        assert len(reader.search_indexed(QUERY, encoder=encoder).result.evidence) == 2
        child = run_child("reopen", catalog)
        child.check_returncode()
        assert child.stdout.strip() == ordered(hit), child.stderr
        print("Fresh async process matched sync evidence, scores and ranks.")

        changed = writer.update(
            tram.document_id,
            "Hill replacement bus boarding at the eastern terminal",
            expected_revision=tram.active_revision,
            operation_key="replace",
        )
        child = run_child("interrupt", catalog)
        assert child.returncode == INTERRUPTED, child.stderr
        unavailable(reader)
        assert reader.search_indexed("bus", strategy="lexical").result.status == "ok"

        second = reader.build_index(encoder)
        assert second.generation != first.generation
        (replacement,) = reader.search_indexed("bus", encoder=encoder, region=HILL).result.evidence
        assert replacement.revision == changed.active_revision
        assert replacement.document_id == tram.document_id
        print(
            "An interrupted build left dense search unavailable. Rebuild delivered the new revision."
        )

        writer.delete(
            river.document_id, expected_revision=river.active_revision, operation_key="delete"
        )
        unavailable(reader)
        assert reader.build_index(encoder).count == 1
        assert reader.search_indexed(QUERY, encoder=encoder, region=Region(1)).result.evidence == ()
        assert reader.cleanup_index()
        print("After deletion and rebuild, the deleted region returned no evidence.")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        action, path = sys.argv[1:]
        if action == "reopen":
            asyncio.run(reopen(Path(path)))
        elif action == "interrupt":
            with NexRAG(database=path, index_profile=PROFILE) as client:
                client.build_index(InterruptedEncoder())
        else:
            raise SystemExit(f"Unknown action: {action}")
    else:
        with TemporaryDirectory() as directory:
            demo(Path(directory, "transit.sqlite"))
