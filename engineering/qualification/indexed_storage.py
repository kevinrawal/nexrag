"""Measure the private #136 storage path against the #133 public fixture."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from nexrag.v1 import _indexed
from nexrag.v1._catalog import Catalog, _index_terms
from nexrag.v1._index_types import REGION_SCHEMA
from nexrag.v1._indexed import Region, SQLiteIndex, SQLiteIndexProfile

from .representative_fixture import DIM, encode, fixture, queries

PROFILE = SQLiteIndexProfile("transit", "crc32-v1", DIM)


class FixtureEncoder:
    revision = PROFILE.revision

    def encode(self, text: str) -> tuple[float, ...]:
        return tuple(encode(text).tolist())


def seed(catalog: Catalog, size: int) -> None:
    """Bulk-load a fresh fixture, one document per occurrence, without timing ingestion."""
    bounds, texts = fixture(size)
    ids = [f"{i:08d}" for i in range(size)]
    with catalog._transaction(write=True) as db:
        db.execute(REGION_SCHEMA)
        db.executemany(
            "INSERT INTO heads VALUES (?,1,?,NULL,?,?)",
            ((key, key, text, key) for key, text in zip(ids, texts, strict=True)),
        )
        db.executemany(
            "INSERT INTO index_regions VALUES (?,?)",
            ((ids[i], r) for r in range(len(bounds) - 1) for i in range(bounds[r], bounds[r + 1])),
        )
        db.execute(
            "INSERT INTO passages(content_id,position,body) SELECT content_id,0,body FROM heads"
        )
        db.create_function("index_terms", 1, _index_terms)
        db.execute("INSERT INTO search(rowid,body) SELECT id,index_terms(body) FROM passages")
        db.execute("UPDATE meta SET epoch=1")


def benchmark(size: int, root: Path) -> None:
    import psutil

    process = psutil.Process()
    path = root / "catalog.db"
    catalog = Catalog(path, create=True)
    seed(catalog, size)
    encoder = FixtureEncoder()
    index = SQLiteIndex(catalog, PROFILE)
    index.build(encoder)
    query_set = [text for text, _ in queries()]
    index.search(query_set[0], encoder=encoder)
    stamps = {}

    def record(point):
        stamps[point] = perf_counter()

    _indexed._checkpoint = record
    record("start")
    index.build(encoder)
    overlap_bytes = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    reopened = SQLiteIndex(Catalog(path), PROFILE)
    record("before_read")
    assert reopened.search(query_set[0], encoder=encoder, top_k=10).result.evidence
    record("after_read")
    timings = {}
    for region in [None, 0, 3, 7, 8]:
        latencies = []
        for query in query_set:
            start = perf_counter()
            result = reopened.search(
                query, encoder=encoder, region=None if region is None else Region(region), top_k=10
            )
            latencies.append((perf_counter() - start) * 1000)
            assert len(result.result.evidence) == (0 if region == 8 else 10)
        timings[str(region)] = round(float(np.percentile(latencies, 95)), 2)
    memory = process.memory_info()
    if os.name == "nt":
        peak = memory.peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )

    def elapsed(start, end):
        return round((stamps[end] - stamps[start]) * 1000, 3)

    print(
        json.dumps(
            dict(
                size=size,
                stage_ms=elapsed("start", "staged"),
                verify_ms=elapsed("staged", "validated"),
                publish_ms=elapsed("validated", "published"),
                lock_ms=elapsed("locked", "published"),
                first_ms=elapsed("before_read", "after_read"),
                p95_ms=timings,
                peak_rss=peak,
                overlap_bytes=overlap_bytes,
                catalog_bytes=path.stat().st_size,
            )
        )
    )


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        benchmark(int(sys.argv[1]), Path(directory))
