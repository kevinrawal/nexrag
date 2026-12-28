"""Measure repeated catalog edits and dense-search availability with an installed NexRAG wheel."""

from __future__ import annotations

import json
import math
import platform
import sqlite3
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter_ns

import psutil

from nexrag import IndexUnavailable, NexRAG
from nexrag.v1 import _indexed
from nexrag.v1._catalog import Catalog
from nexrag.v1._indexed import SQLiteIndex

# Qualification fixtures stay in the checkout while the public SDK is imported
# from the candidate wheel in an isolated interpreter.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from engineering.qualification.indexed_storage import PROFILE, FixtureEncoder, seed  # noqa: E402
from engineering.qualification.representative_fixture import DIM, TIE_TEXT, queries  # noqa: E402

EDIT_COUNT = 5


def elapsed_ms(start: int) -> float:
    return (perf_counter_ns() - start) / 1_000_000


def files_bytes(folder: Path) -> int:
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())


class TimedEncoder(FixtureEncoder):
    def __init__(self) -> None:
        self.total_ms = 0.0
        self.calls = 0

    def encode(self, text: str) -> tuple[float, ...]:
        start = perf_counter_ns()
        result = super().encode(text)
        self.total_ms += elapsed_ms(start)
        self.calls += 1
        return result


def run(rows: int, folder: Path) -> dict[str, object]:
    db = folder / "catalog.sqlite"
    seed(Catalog(db, create=True), rows)
    process = psutil.Process()
    rss_start = process.memory_info().rss
    sampled_peak = [rss_start]
    stop_sampling = Event()

    def sample_rss() -> None:
        while not stop_sampling.wait(0.005):
            sampled_peak[0] = max(sampled_peak[0], process.memory_info().rss)

    sampler = Thread(target=sample_rss, daemon=True)
    sampler.start()
    try:
        result = _measure_run(rows, folder, db, rss_start)
    finally:
        stop_sampling.set()
        sampler.join()
    current = process.memory_info().rss
    sampled_peak[0] = max(sampled_peak[0], current)
    result["rss_end_bytes"] = current
    result["rss_sampled_peak_bytes"] = sampled_peak[0]
    return result


def _measure_run(
    rows: int,
    folder: Path,
    db: Path,
    rss_start: int,
) -> dict[str, object]:
    checkpoints: dict[str, int] = {}
    encoder = TimedEncoder()
    key = "00000000"
    edit_queries = list(queries())
    # The fixture seeder writes the initial revision directly for speed.
    revision = key
    with (
        NexRAG(database=db, index_profile=PROFILE) as pinned,
        NexRAG(database=db, index_profile=PROFILE) as operator,
    ):
        initial = pinned.build_index(encoder)
        pinned.search_indexed(TIE_TEXT, encoder=encoder, top_k=10)
        before_edit_bytes = files_bytes(folder)
        edit_durations = []
        final_text = ""
        unavailable_start = perf_counter_ns()
        for number in range(EDIT_COUNT):
            final_text = f"Operational edit revision {number + 1}: {edit_queries[number][0]}"
            start = perf_counter_ns()
            receipt = operator.update(
                key,
                final_text,
                expected_revision=revision,
                operation_key=f"sprint16-142-edit-{number + 1}",
            )
            edit_durations.append(elapsed_ms(start))
            revision = receipt.active_revision
            try:
                pinned.search_indexed(TIE_TEXT, encoder=encoder, top_k=10)
            except IndexUnavailable:
                pass
            else:
                raise AssertionError("dense search succeeded during the unavailable interval")

        unavailable_ms = elapsed_ms(unavailable_start)
        checkpoints.clear()
        previous_checkpoint = _indexed._checkpoint
        _indexed._checkpoint = lambda point: checkpoints.setdefault(point, perf_counter_ns())
        build_encoder = TimedEncoder()
        build_start = perf_counter_ns()
        try:
            rebuilt = operator.build_index(build_encoder)
        finally:
            _indexed._checkpoint = previous_checkpoint
        build_ms = elapsed_ms(build_start)
        build_encoder_ms = build_encoder.total_ms
        build_encoder_calls = build_encoder.calls
        overlap_bytes = files_bytes(folder)
        assert rebuilt.count == rows and rebuilt.generation != initial.generation
        first_start = perf_counter_ns()
        deferred_cleanup: list[bool] = []

        def check_cleanup_during_read(point: str) -> None:
            if point == "ranked":
                deferred_cleanup.append(SQLiteIndex(Catalog(db), PROFILE).cleanup())

        _indexed._checkpoint = check_cleanup_during_read
        try:
            result = operator.search_indexed(final_text, encoder=build_encoder, top_k=10)
        finally:
            _indexed._checkpoint = previous_checkpoint
        first_verified_ms = elapsed_ms(first_start)
        unavailable_through_verified_ms = elapsed_ms(unavailable_start)
        assert len(result.result.evidence) == 10
        assert any(
            item.document_id == key and item.text == final_text for item in result.result.evidence
        )
        cleanup_while_pinned = deferred_cleanup == [False]
        if not cleanup_while_pinned:
            raise AssertionError("cleanup did not defer while the reader held its query pin")
        cleanup_after_read = SQLiteIndex(Catalog(db), PROFILE).cleanup()
        assert cleanup_after_read

        cold = []
        for text, _ in edit_queries[:10]:
            with NexRAG(database=db, index_profile=PROFILE) as cold_reader:
                start = perf_counter_ns()
                cold_reader.search_indexed(text, encoder=build_encoder, top_k=10)
                cold.append(elapsed_ms(start))
        cold_p95 = sorted(cold)[math.ceil(0.95 * len(cold)) - 1]

        warm = []
        query_texts = [text for text, _ in edit_queries]
        for text in query_texts:
            start = perf_counter_ns()
            operator.search_indexed(text, encoder=build_encoder, top_k=10)
            warm.append(elapsed_ms(start))
        warm_p95 = sorted(warm)[math.ceil(0.95 * len(warm)) - 1]

    return {
        "rows": rows,
        "dimensions": DIM,
        "edits": EDIT_COUNT,
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "platform": platform.platform(),
        "initial_build_generation": initial.generation,
        "rebuild_generation": rebuilt.generation,
        "edit_ms_each": [round(value, 2) for value in edit_durations],
        "unavailable_interval_ms_first_edit_start_through_fifth_edit": round(unavailable_ms, 2),
        "unavailable_interval_ms_first_edit_start_through_first_verified_read": round(
            unavailable_through_verified_ms, 2
        ),
        "rebuild_ms": round(build_ms, 2),
        "encoder_calls_during_rebuild": build_encoder_calls,
        "encoder_ms_during_rebuild": round(build_encoder_ms, 2),
        "stage_ms": round((checkpoints["staged"] - build_start) / 1_000_000, 2),
        "readback_and_membership_ms": round(
            (checkpoints["validated"] - checkpoints["staged"]) / 1_000_000, 2
        ),
        "publish_ms": round((checkpoints["published"] - checkpoints["validated"]) / 1_000_000, 2),
        "first_verified_dense_read_ms": round(first_verified_ms, 2),
        "first_verified_dense_read_includes_ranked_pin_probe": True,
        "fresh_reader_first_read_samples": len(cold),
        "fresh_reader_first_read_p95_ms_nearest_rank": round(cold_p95, 2),
        "warm_query_samples": len(warm),
        "warm_query_p95_ms_nearest_rank": round(warm_p95, 2),
        "rss_start_bytes": rss_start,
        "catalog_and_both_generations_bytes_before_cleanup": overlap_bytes,
        "catalog_and_index_bytes_before_edits": before_edit_bytes,
        "cleanup_while_pinned": cleanup_while_pinned,
        "cleanup_after_read": cleanup_after_read,
        "remaining_bytes_after_cleanup": files_bytes(folder),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2 or int(sys.argv[1]) not in (10_000, 100_000):
        raise SystemExit("usage: indexed_operations.py {10000|100000}")
    with TemporaryDirectory(prefix="nexrag-operations-") as temporary:
        print(json.dumps(run(int(sys.argv[1]), Path(temporary)), indent=2))
