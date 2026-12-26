"""Measure local retrieval for a deterministic two-tenant corpus."""

from __future__ import annotations

import math
import statistics
import time
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory

from nexrag.v1 import Action, EvidenceCache, Grant, NexRAG, Scope


class FixturePolicy:
    def authorize(self, scope: Scope, action: Action) -> Grant:
        return Grant("benchmark-1")


def measure(directory: Path) -> None:
    path = directory / "bench.sqlite"
    authority = FixturePolicy()
    with (
        NexRAG(
            database=path,
            scope=Scope("public-a", "rail", "reader"),
            policy=authority,
            cache=EvidenceCache(),
        ) as local,
        NexRAG(
            database=path, scope=Scope("public-b", "rail", "reader"), policy=authority
        ) as foreign,
    ):
        expected = []
        for index in range(50):
            text = f"Timetable route{index} leaves daily"
            item = local.ingest(text, operation_key=f"local-{index}")
            expected.append(item.document_id)
            assert (
                foreign.ingest(text, operation_key=f"foreign-{index}").document_id
                != item.document_id
            )

        for index in range(len(expected)):
            local.retrieve(f"route{index}", top_k=1)

        timings = []
        hits = 0
        tracemalloc.start()
        for index in range(250):
            route = index % len(expected)
            start = time.perf_counter()
            result = local.retrieve(f"route{route}", top_k=1)
            timings.append((time.perf_counter() - start) * 1_000)
            if tuple(hit.document_id for hit in result.evidence) == (expected[route],):
                hits += 1
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        p95 = sorted(timings)[math.ceil(len(timings) * 0.95) - 1]
        assert hits == len(timings)
        print(f"Recall@1: {hits / len(timings):.3f}")
        print(f"Warm p50: {statistics.median(timings):.3f} ms")
        print(f"Warm p95: {p95:.3f} ms")
        print(f"Peak traced Python allocations: {peak:,} bytes")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        measure(Path(directory))
