"""Measure NexRAG 1.0 exact retrieval with synthetic public SQLite catalogs."""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sqlite3
import statistics
import subprocess
import sys
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from nexrag.v1 import CapacityError, NexRAG
from nexrag.v1.hybrid import RankedResult, Strategy

SIZES = (10, 100, 1_000)
STRATEGIES: tuple[Strategy, ...] = ("lexical", "dense", "hybrid")
QUERY = "signal"
DIMENSIONS = 2
TOP_K = 5
DEFAULT_SEED = 105
DEFAULT_SAMPLES = 10


class CountingEncoder:
    revision = "exact-benchmark-v1"

    def __init__(self) -> None:
        self.query_calls = 0
        self.document_calls = 0

    def encode(self, text: str) -> tuple[float, ...]:
        # The exact query is disjoint from every fixture passage.
        if text == QUERY:
            self.query_calls += 1
        else:
            self.document_calls += 1
        return (1.0, 0.0) if text.startswith(QUERY) else (0.0, 1.0)

    def counts(self) -> dict[str, int]:
        return {"query": self.query_calls, "document": self.document_calls}


@dataclass(frozen=True)
class Passage:
    document_id: str
    revision: str
    matches: bool
    source: str


@dataclass(frozen=True)
class Case:
    name: str
    document_ids: frozenset[str] | None = None
    source: str | None = None

    def accepts(self, row: Passage) -> bool:
        return (self.document_ids is None or row.document_id in self.document_ids) and (
            self.source is None or row.source == self.source
        )


def populate(path: Path, count: int, seed: int) -> list[Passage]:
    rng = random.Random(seed)
    passages = []
    with NexRAG(database=path) as client:
        for index in range(count):
            matches = index < 2 or rng.randrange(4) != 0
            source = "guide" if index % 3 != 2 else "notes"
            text = f"{'signal' if matches else 'waypoint'} timetable entry {index}"
            operation = f"exact-v1-{seed}-{index}"
            receipt = client.ingest(text, source=source, operation_key=operation)
            if index == 0:
                receipt = client.update(
                    receipt.document_id,
                    text + " revised",
                    expected_revision=receipt.active_revision or "",
                    operation_key=f"{operation}-revision",
                )
            assert receipt.active_revision is not None
            passages.append(Passage(receipt.document_id, receipt.active_revision, matches, source))
    return passages


def measure[T](operation: Callable[[], T]) -> tuple[T, float, int]:
    tracemalloc.start()
    try:
        start = perf_counter_ns()
        result = operation()
        elapsed_ms = (perf_counter_ns() - start) / 1_000_000
        _, peak = tracemalloc.get_traced_memory()
        return result, elapsed_ms, peak
    finally:
        tracemalloc.stop()


def phase(
    times: list[float], peaks: list[int], encoder: CountingEncoder | None = None
) -> dict[str, object]:
    return {
        "samples": len(times),
        "p50_ms": statistics.median(times),
        "p95_ms": sorted(times)[math.ceil(len(times) * 0.95) - 1],
        "peak_python_bytes": max(peaks),
        "encoding_calls": encoder.counts() if encoder else {"query": 0, "document": 0},
    }


def ordered_hits(result: RankedResult) -> list[dict[str, object]]:
    return [
        {
            "document_id": hit.document_id,
            "revision": hit.revision,
            "position": hit.position,
            "score": hit.score,
            "branch_ranks": list(ranks),
        }
        for hit, ranks in zip(result.result.evidence, result.branch_ranks, strict=True)
    ]


def reference_hits(eligible: list[Passage], strategy: Strategy) -> list[dict[str, object]]:
    # Matching passages have lexical overlap and cosine 1. Others have cosine 0.
    # Both branches break ties by identity, so matching ranks agree.
    ordered = sorted(eligible, key=lambda row: (not row.matches, row.document_id))
    hits = []
    for rank, row in enumerate(ordered[:TOP_K], 1):
        if strategy == "lexical" and not row.matches:
            break
        lexical_rank = rank if row.matches and strategy != "dense" else None
        dense_rank = rank if strategy != "lexical" else None
        score = float(row.matches)
        if strategy == "hybrid":
            score = (2 if row.matches else 1) / (60 + rank)
        hits.append(
            {
                "document_id": row.document_id,
                "revision": row.revision,
                "position": 0,
                "score": score,
                "branch_ranks": [lexical_rank, dense_rank],
            }
        )
    return hits


def benchmark_case(
    path: Path, case: Case, eligible: list[Passage], strategy: Strategy, samples: int
) -> dict[str, object]:
    cold_encoder = CountingEncoder()
    warm_encoder = CountingEncoder()

    def search(client: NexRAG, encoder: CountingEncoder) -> RankedResult:
        return client.search_exact(
            QUERY,
            strategy=strategy,
            encoder=encoder,
            document_ids=case.document_ids,
            source=case.source,
            top_k=TOP_K,
        )

    with NexRAG(database=path) as client:
        cold, cold_ms, cold_peak = measure(lambda: search(client, cold_encoder))
        hits = ordered_hits(cold)
        assert hits == reference_hits(eligible, strategy), (case.name, strategy, "cold ranking")
        assert cold.underfilled == (len(hits) < TOP_K)
        warm_times = []
        warm_peaks = []
        for _ in range(samples):
            result, elapsed_ms, peak = measure(lambda: search(client, warm_encoder))
            assert ordered_hits(result) == hits, (case.name, strategy, "warm ranking")
            warm_times.append(elapsed_ms)
            warm_peaks.append(peak)

    return {
        "scenario": case.name,
        "strategy": strategy,
        "eligible_passages": len(eligible),
        "ordered_hits": hits,
        "cold": phase([cold_ms], [cold_peak], cold_encoder),
        "warm": phase(warm_times, warm_peaks, warm_encoder),
    }


def benchmark_catalog(path: Path, count: int, seed: int, samples: int) -> dict[str, object]:
    reused = path.exists()
    passages, setup_ms, setup_peak = measure(lambda: populate(path, count, seed))
    cases = (
        Case("ties"),
        Case("filtered", frozenset(row.document_id for row in passages[::2]), "guide"),
        Case("empty", source="absent"),
    )
    measurements = []
    for case in cases:
        eligible = [row for row in passages if case.accepts(row)]
        for strategy in STRATEGIES:
            measurements.append(benchmark_case(path, case, eligible, strategy, samples))
    return {
        "passages": count,
        "setup_mode": "replay" if reused else "create",
        "setup": phase([setup_ms], [setup_peak]),
        "disk_bytes": catalog_bytes(path),
        "measurements": measurements,
    }


def catalog_bytes(path: Path) -> int:
    files = (path, path.with_suffix(".sqlite-wal"), path.with_suffix(".sqlite-shm"))
    return sum(file.stat().st_size for file in files if file.exists())


def capacity_probe(path: Path, seed: int) -> dict[str, object]:
    reused = path.exists()
    _, setup_ms, setup_peak = measure(lambda: populate(path, 1_001, seed))

    def attempt(client: NexRAG, strategy: Strategy, encoder: CountingEncoder) -> str:
        try:
            client.search_exact(QUERY, strategy=strategy, encoder=encoder, top_k=TOP_K)
        except CapacityError:
            return "CapacityError"
        return "success"

    outcomes = []
    for strategy in STRATEGIES:
        encoder = CountingEncoder()
        with NexRAG(database=path) as client:
            outcome, elapsed_ms, peak = measure(partial(attempt, client, strategy, encoder))
        outcomes.append(
            {
                "strategy": strategy,
                "outcome": outcome,
                "cold": phase([elapsed_ms], [peak], encoder),
            }
        )
    return {
        "passages": 1_001,
        "setup_mode": "replay" if reused else "create",
        "setup": phase([setup_ms], [setup_peak]),
        "disk_bytes": catalog_bytes(path),
        "outcomes": outcomes,
    }


def run(directory: Path, seed: int, samples: int) -> dict[str, object]:
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], stdout=subprocess.PIPE, text=True, cwd=root, check=True
    ).stdout.strip()
    return {
        "schema_version": 1,
        "commit": commit,
        "environment": {
            "python": sys.version,
            "sqlite": sqlite3.sqlite_version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "nexrag": version("nexrag"),
        },
        "seed": seed,
        "dimensions": DIMENSIONS,
        "encoder_revision": CountingEncoder.revision,
        "warm_samples_per_case": samples,
        "top_k": TOP_K,
        "catalogs": [
            benchmark_catalog(directory / f"exact-{seed}-{count}.sqlite", count, seed, samples)
            for count in SIZES
        ],
        "capacity": capacity_probe(directory / f"exact-{seed}-1001.sqlite", seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--catalog-dir", type=Path, help="Keep SQLite fixtures for a replay.")
    parser.add_argument("--output", type=Path, help="Write JSON here instead of standard output.")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.catalog_dir:
        args.catalog_dir.mkdir(parents=True, exist_ok=True)
        report = run(args.catalog_dir, args.seed, args.samples)
    else:
        with TemporaryDirectory(prefix="nexrag-exact-") as directory:
            report = run(Path(directory), args.seed, args.samples)

    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    else:
        sys.stdout.write(serialized)


if __name__ == "__main__":
    main()
