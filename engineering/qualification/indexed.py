# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.4.6", "psutil==7.2.2", "usearch==2.26.6"]
# ///
"""Run one public fixture size per process. See indexed.md for interpretation."""

import argparse
import json
import math
import os
import platform
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import psutil
import usearch
from usearch.index import Index

K, DIM, REGIONS, SEED = 10, 96, 8, 123
TOPICS = 100
TIE = TOPICS


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def timing(samples):
    return {
        "p50_ms": median(samples),
        "p95_ms": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
    }


def encode(centers, topics, seed):
    """Unit vectors clustered by timetable route. Duplicate tie passages exactly."""
    noise = np.random.default_rng(seed).standard_normal((len(topics), DIM), dtype=np.float32)
    noise[topics == TIE] = 0
    vectors = centers[topics] + noise * 0.8
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def body(topic, key):
    if topic == TIE:
        return f"weekday timetable route{topic} northbound express service"
    label = "weekday" if key % 3 else f"route{topic}"
    return f"{label} timetable route{topic} northbound express trip{key}"


class Lexical:
    def __init__(self, db, topics):
        self.db = db
        db.executescript("""
            CREATE TABLE heads(id INTEGER PRIMARY KEY, region INTEGER);
            CREATE TABLE passages(id INTEGER PRIMARY KEY, head INTEGER UNIQUE);
            CREATE VIRTUAL TABLE search USING fts5(body);
        """)
        with db:
            db.executemany(
                "INSERT INTO heads VALUES (?,?)", ((i, i % REGIONS) for i in range(len(topics)))
            )
            db.execute("INSERT INTO passages SELECT id,id FROM heads")
            db.executemany(
                "INSERT INTO search(rowid,body) VALUES (?,?)",
                ((i, body(topic, i)) for i, topic in enumerate(topics)),
            )

    def search(self, topic, region):
        rows = self.db.execute(
            """
            SELECT h.id FROM search JOIN passages p ON p.id=search.rowid
            JOIN heads h ON h.id=p.head
            WHERE search MATCH ? AND (? IS NULL OR h.region=?)
            ORDER BY search.rank,h.id LIMIT ?
        """,
            (f'"route{topic}"', region, region, K),
        )
        return [key for (key,) in rows]

    def change(self, key, old, new):
        with self.db as db:
            if old is not None:
                db.execute("DELETE FROM search WHERE rowid=?", (key,))
                db.execute("DELETE FROM passages WHERE id=?", (key,))
                db.execute("DELETE FROM heads WHERE id=?", (key,))
            if new is not None:
                db.execute("INSERT INTO heads VALUES (?,?)", (key, key % REGIONS))
                db.execute("INSERT INTO passages VALUES (?,?)", (key, key))
                db.execute("INSERT INTO search(rowid,body) VALUES (?,?)", (key, body(new, key)))


class Dense:
    def __init__(self, vectors):
        self.parts = {}
        for region in range(REGIONS):
            part = Index(
                ndim=DIM,
                metric="cos",
                dtype="f32",
                connectivity=16,
                expansion_add=128,
                expansion_search=96,
            )
            ids = np.arange(region, len(vectors), REGIONS, dtype=np.uint64)
            part.add(ids, vectors[ids], threads=1)
            self.parts[region] = part

    def search(self, vector, region):
        hits = []
        for label, part in self.parts.items():
            if region is None or label == region:
                matches = part.search(vector, count=K, threads=1)
                hits.extend(zip(matches.distances.tolist(), matches.keys.tolist(), strict=True))
        return [key for _, key in sorted(hits)[:K]]

    def change(self, key, old, new):
        part = self.parts[key % REGIONS]
        if old is not None:
            if not part.remove(key, threads=1):
                raise AssertionError("missing vector on removal")
        if new is not None:
            part.add(key, new, threads=1)


def visibility(index, key, first, second):
    """Time mutation through first verified read, including old query on replacement."""
    result = {}
    for action, old, new in (
        ("insert", None, first),
        ("replace", first, second),
        ("delete", second, None),
    ):
        start = perf_counter_ns()
        index.change(key, old, new)
        if new is not None and index.search(new, None)[:1] != [key]:
            raise AssertionError(f"{action}: missing new head")
        if old is not None and key in index.search(old, None):
            raise AssertionError(f"{action}: stale hit")
        result[action] = elapsed(start)
    return result


def measure(index, queries, expected, region):
    samples, recalls, ordered = [], [], 0
    first_mismatch = None
    index.search(queries[0], region)
    for query, truth in zip(queries, expected, strict=True):
        start = perf_counter_ns()
        hits = index.search(query, region)
        samples.append(elapsed(start))
        if len(set(hits)) != len(hits) or len(hits) != len(truth):
            raise AssertionError("duplicate or unexpected result count")
        if region is not None and any(key % REGIONS != region for key in hits):
            raise AssertionError("filter violation")
        ordered += hits == truth
        if hits != truth and first_mismatch is None:
            first_mismatch = {"expected": truth, "actual": hits}
        if truth:
            recalls.append(len(set(hits).intersection(truth)) / len(truth))
    return {
        **timing(samples),
        "recall_at_10": mean(recalls) if recalls else None,
        "ordered_matches": ordered,
        "first_mismatch": first_mismatch,
        "samples": len(samples),
    }


def run(size, root, db):
    report = dict(
        size=size,
        seed=SEED,
        platform=platform.platform(),
        python=platform.python_version(),
        sqlite=sqlite3.sqlite_version,
        usearch=usearch.__version__,
        numpy=np.__version__,
    )
    ids = np.arange(size)
    topics = ids // REGIONS % TOPICS
    topics[:REGIONS] = TIE
    topics[3 : 16 * REGIONS : REGIONS] = TIE  # Exceed K within a single partition.
    start = perf_counter_ns()
    centers = np.random.default_rng(SEED).standard_normal((TOPICS + 3, DIM), dtype=np.float32)
    vectors = encode(centers, topics, SEED + 1)
    report["document_encoding_ms"] = elapsed(start)
    query_times, queries = [], []
    for topic in range(TOPICS + 3):
        start = perf_counter_ns()
        queries.append(encode(centers, np.array([topic]), SEED + 2 + topic)[0])
        query_times.append(elapsed(start))
    # Mixed-route requests probe the gaps between clusters.
    report["query_encoding"] = timing(query_times)
    mixed, mix_times = [], []
    for i in range(TOPICS):
        start = perf_counter_ns()
        pair = queries[i] + queries[(i + 1) % TOPICS]
        mixed.append(pair / np.linalg.norm(pair))
        mix_times.append(elapsed(start))
    report["mix_encoding"] = timing(mix_times)
    rss = psutil.Process()
    report["rss_bytes"] = memory = {"fixture": rss.memory_info().rss}
    start = perf_counter_ns()
    fts = Lexical(db, topics)
    report["fts_build_ms"] = elapsed(start)
    memory["with_fts"] = rss.memory_info().rss
    start = perf_counter_ns()
    ann = Dense(vectors)
    report["ann_build_ms"] = elapsed(start)
    memory["with_both"] = rss.memory_info().rss
    for region, part in ann.parts.items():
        part.save(str(root / f"{region}.ann"))
    report["ann_bytes"] = sum(path.stat().st_size for path in root.glob("*.ann"))
    report["fts_bytes"] = (root / "fts.db").stat().st_size
    report["cases"] = cases = {}
    for name, region, terms in (
        ("all", None, range(TOPICS)),
        ("region", 3, range(TOPICS)),
        ("ties", None, [TIE] * 20),
        ("cutoff", 3, [TIE] * 20),
        ("empty", REGIONS, range(20)),
        ("mixed", None, None),
    ):
        eligible = ids if region is None else ids[ids % REGIONS == region]
        selected = vectors if region is None else vectors[eligible]
        dense_queries = mixed if terms is None else [queries[t] for t in terms]
        # Full scan on unit vectors. Include all cutoff ties before sorting by score and ID.
        scan_times, exact = [], []
        for query in dense_queries:
            start = perf_counter_ns()
            scores = selected @ query
            cutoff = np.partition(scores, -K)[-K] if len(scores) >= K else -np.inf
            candidates = np.flatnonzero(scores >= cutoff)
            order = np.argsort(-scores[candidates], kind="stable")
            exact.append(eligible[candidates[order[:K]]].tolist())
            scan_times.append(elapsed(start))
        cases[name] = {
            "eligible": len(eligible),
            "scan": timing(scan_times),
            "ann": measure(ann, dense_queries, exact, region),
        }
        if terms is None:
            continue  # No lexical query analogue for interpolated vectors.
        # Fixed length, single term. BM25 increases with frequency, then ID breaks ties.
        repeated = (eligible % 3 == 0) & (topics[eligible] != TIE)
        by_frequency = np.concatenate((eligible[repeated], eligible[~repeated]))
        lexical = [by_frequency[topics[by_frequency] == term][:K].tolist() for term in terms]
        cases[name]["fts"] = measure(fts, terms, lexical, region)
        if cases[name]["fts"]["ordered_matches"] != len(terms):
            raise AssertionError("FTS oracle disagreement")
    report["visibility_ms"] = {
        "fts": visibility(fts, size, TIE + 1, TIE + 2),
        "ann": visibility(ann, size, queries[-2], queries[-1]),
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", type=int, choices=(10_000, 100_000))
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        path = Path(directory)
        with closing(sqlite3.connect(path / "fts.db")) as connection:
            print(json.dumps(run(args.size, path, connection), indent=2))
