"""Repeat the exact-search baseline with independent cold storage for each case."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_exact import (
    DEFAULT_SAMPLES,
    DEFAULT_SEED,
    DIMENSIONS,
    QUERY,
    SIZES,
    STRATEGIES,
    TOP_K,
    Case,
    CountingEncoder,
    catalog_bytes,
    measure,
    ordered_hits,
    phase,
    populate,
    reference_hits,
)

from nexrag import NexRAG, SQLiteVectorProfile
from nexrag.v1 import CapacityError
from nexrag.v1.hybrid import RankedResult, Strategy

PROFILE = SQLiteVectorProfile("qualification/benchmark", CountingEncoder.revision, DIMENSIONS)


def timed_searches(
    path: Path, case: Case, strategy: Strategy, samples: int, managed: bool
) -> tuple[RankedResult, dict[str, object]]:
    def search(client: NexRAG, encoder: CountingEncoder) -> RankedResult:
        return client.search_exact(
            QUERY,
            strategy=strategy,
            encoder=encoder,
            source=case.source,
            document_ids=case.document_ids,
            top_k=TOP_K,
        )

    profile = PROFILE if managed else None
    cold = CountingEncoder()
    warm = CountingEncoder()
    times = []
    peaks = []
    with NexRAG(database=path, vector_profile=profile) as client:
        initial, cold_ms, cold_peak = measure(lambda: search(client, cold))
        # Reopening between cold and warm also checks durable reuse.
    with NexRAG(database=path, vector_profile=profile) as client:
        for _ in range(samples):
            result, elapsed_ms, peak = measure(lambda: search(client, warm))
            assert ordered_hits(result) == ordered_hits(initial)
            assert result.underfilled == initial.underfilled
            times.append(elapsed_ms)
            peaks.append(peak)
    return initial, {
        "cold": phase([cold_ms], [cold_peak], cold),
        "warm": phase(times, peaks, warm),
        "disk_bytes": catalog_bytes(path),
    }


def run(directory: Path, samples: int) -> dict[str, object]:
    cases = []
    for count in SIZES:
        fixture = directory / f"fixture-{count}.sqlite"
        passages = populate(fixture, count, DEFAULT_SEED)
        selections = (
            Case("ties"),
            Case("filtered", frozenset(row.document_id for row in passages[::2]), "guide"),
            Case("empty", source="absent"),
        )
        for case in selections:
            eligible = [row for row in passages if case.accepts(row)]
            for strategy in STRATEGIES:
                baseline_path = directory / f"{count}-{case.name}-{strategy}-baseline.sqlite"
                managed_path = directory / f"{count}-{case.name}-{strategy}-managed.sqlite"
                shutil.copyfile(fixture, baseline_path)
                shutil.copyfile(fixture, managed_path)
                baseline, off = timed_searches(baseline_path, case, strategy, samples, False)
                candidate, on = timed_searches(managed_path, case, strategy, samples, True)
                expected = reference_hits(eligible, strategy)
                assert ordered_hits(baseline) == ordered_hits(candidate) == expected
                assert baseline.underfilled == candidate.underfilled
                cases.append(
                    {
                        "passages": count,
                        "eligible": len(eligible),
                        "scenario": case.name,
                        "strategy": strategy,
                        "disabled": off,
                        "enabled": on,
                    }
                )

    capacity_path = directory / "capacity.sqlite"
    populate(capacity_path, 1_001, DEFAULT_SEED)
    for profile in (None, PROFILE):
        with NexRAG(database=capacity_path, vector_profile=profile) as client:
            for strategy in STRATEGIES:
                encoder = CountingEncoder()
                try:
                    client.search_exact(QUERY, strategy=strategy, encoder=encoder, top_k=TOP_K)
                except CapacityError:
                    assert encoder.counts() == {"document": 0, "query": 0}
                else:
                    raise AssertionError(f"Capacity was not enforced for {strategy}.")
    return {"samples": samples, "capacity": "CapacityError", "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    with TemporaryDirectory(prefix="nexrag-vector-qualification-") as directory:
        print(json.dumps(run(Path(directory), args.samples), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
