"""Time the installed SQLite indexed SDK on the #133 representative fixture."""

from __future__ import annotations

import argparse
import json
import math
import platform
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter_ns

import psutil
from engineering.qualification.indexed_storage import PROFILE, FixtureEncoder, seed
from engineering.qualification.representative_fixture import (
    DIM,
    REGIONS,
    SEED,
    TIE_TEXT,
    queries,
)

from nexrag import NexRAG, Region
from nexrag.v1._catalog import Catalog

TOP_K = 10


@contextmanager
def sampled_rss() -> Iterator[dict[str, int]]:
    process = psutil.Process()
    start = process.memory_info().rss
    peak = start
    report = {"start_bytes": start}
    stop = Event()

    def take_samples() -> None:
        nonlocal peak
        while not stop.wait(0.005):
            peak = max(peak, process.memory_info().rss)

    thread = Thread(target=take_samples)
    thread.start()
    try:
        yield report
    finally:
        stop.set()
        thread.join()
        report["end_bytes"] = process.memory_info().rss
        report["sampled_peak_bytes"] = max(peak, report["end_bytes"])


def elapsed_ms(start: int) -> float:
    return (perf_counter_ns() - start) / 1_000_000


def storage_bytes(folder: Path) -> int:
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())


def workloads() -> Iterator[tuple[str, int | None, list[str]]]:
    ordinary = [text for text, _ in queries()]
    mixed = [f"{text} and {other}" for text, other in zip(ordinary[:-3], ordinary[3:], strict=True)]
    ties = [TIE_TEXT] * 24
    yield "all", None, ordinary
    yield "frequent_region", 0, ordinary
    yield "medium_region", 3, ordinary
    yield "rare_region", 7, ordinary
    yield "empty_region", len(REGIONS), ordinary
    yield "mixed", None, mixed
    yield "ties_all", None, ties
    yield "ties_frequent", 0, ties
    yield "ties_medium", 3, ties
    yield "ties_rare", 7, ties


def measure_queries(client: NexRAG, rows: int) -> dict[str, dict[str, float | int]]:
    encoder = FixtureEncoder()
    report = {}
    bounds = [0]
    for share in REGIONS:
        bounds.append(bounds[-1] + rows * share // 100)
    bounds.append(rows)
    for name, region, workload in workloads():
        region_filter = None if region is None else Region(region)
        lower, upper = (0, rows) if region is None else bounds[region : region + 2]
        eligible = upper - lower
        tie_ids = [f"{key:08d}" for key in range(lower, lower + min(TOP_K, eligible))]
        client.search_indexed(workload[0], encoder=encoder, region=region_filter, top_k=TOP_K)
        samples = []
        for text in workload:
            start = perf_counter_ns()
            result = client.search_indexed(text, encoder=encoder, region=region_filter, top_k=TOP_K)
            samples.append(elapsed_ms(start))
            evidence = result.result.evidence
            assert len(evidence) == min(eligible, TOP_K)
            assert all(item.position == 0 for item in evidence)
            if region is not None:
                assert all(lower <= int(item.document_id) < upper for item in evidence)
            if text == TIE_TEXT:
                assert [item.document_id for item in evidence] == tie_ids
        report[name] = {
            "eligible": eligible,
            "samples": len(samples),
            "p95_ms": sorted(samples)[math.ceil(len(samples) * 0.95) - 1],
        }

    ordinary = [text for text, _ in queries()]
    client.search_indexed(ordinary[0], strategy="lexical", top_k=TOP_K)
    samples = []
    for text in ordinary:
        start = perf_counter_ns()
        client.search_indexed(text, strategy="lexical", top_k=TOP_K)
        samples.append(elapsed_ms(start))
    report["lexical_all"] = {
        "eligible": rows,
        "samples": len(samples),
        "p95_ms": sorted(samples)[math.ceil(len(samples) * 0.95) - 1],
    }
    return report


def run(rows: int, folder: Path) -> dict[str, object]:
    database = folder / "transit.sqlite"
    seed(Catalog(database, create=True), rows)
    before_index_bytes = storage_bytes(folder)
    with NexRAG(database=database, index_profile=PROFILE) as client:
        with sampled_rss() as build_rss:
            start = perf_counter_ns()
            snapshot = client.build_index(FixtureEncoder())
            build_ms = elapsed_ms(start)
        assert snapshot.count == rows
    after_index_bytes = storage_bytes(folder)
    with NexRAG(database=database, index_profile=PROFILE) as client:
        with sampled_rss() as query_rss:
            start = perf_counter_ns()
            first = client.search_indexed(TIE_TEXT, encoder=FixtureEncoder(), top_k=TOP_K)
            first_verified_read_ms = elapsed_ms(start)
            assert [item.document_id for item in first.result.evidence] == [
                f"{key:08d}" for key in range(TOP_K)
            ]
            result = measure_queries(client, rows)
    return {
        "rows": rows,
        "dimensions": DIM,
        "seed": SEED,
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "platform": platform.platform(),
        "numpy": version("numpy"),
        "first_build_ms": build_ms,
        "first_verified_read_ms": first_verified_read_ms,
        "catalog_bytes_before_build": before_index_bytes,
        "catalog_and_index_bytes_after_build": after_index_bytes,
        "rss": {"build": build_rss, "cold_and_warm_query": query_rss},
        "queries": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=int, choices=(10_000, 100_000))
    args = parser.parse_args()
    with TemporaryDirectory() as temporary:
        print(json.dumps(run(args.rows, Path(temporary)), indent=2))
