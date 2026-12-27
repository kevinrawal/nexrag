# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.4.6", "psutil==7.2.2", "usearch==2.26.6"]
# ///
"""Run one public representative corpus size per process. See representative.md."""

import argparse
import json
import platform
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter_ns

import numpy as np
import psutil
import usearch
from indexed import elapsed, timing
from representative_fixture import (
    DIM,
    REGIONS,
    REPLACEMENT,
    SEED,
    TIE_TEXT,
    duplicate_groups,
    encode,
    fixture,
    queries,
)
from usearch.index import Index

K = 10
RECALL_GATE = 0.95
SPEEDUP_GATE = 0.25
EMPTY_REGION = len(REGIONS)


@contextmanager
def sampled_peak():
    """Sample own RSS throughout a phase, including both endpoints."""
    process = psutil.Process()
    report = {"start_bytes": process.memory_info().rss}
    peak = report["start_bytes"]
    done = Event()

    def sample():
        nonlocal peak
        while not done.wait(0.005):
            peak = max(peak, process.memory_info().rss)

    sampler = Thread(target=sample)
    sampler.start()
    try:
        yield report
    finally:
        done.set()
        sampler.join()
        report["end_bytes"] = process.memory_info().rss
        report["sampled_peak_bytes"] = max(peak, report["end_bytes"])


def select_region(filters):
    if not filters:
        return None
    if set(filters) != {"region"} or type(filters["region"]) is not int or filters["region"] < 0:
        raise ValueError("only region equality on a nonnegative integer is supported")
    return filters["region"]


def partitions(region):
    if region is None:
        return range(len(REGIONS))
    return (region,) if region < len(REGIONS) else ()


def scores_for(vectors, vector):
    # Keep each row's accumulation order the same for full scans and reranking.
    return np.einsum("ij,j->i", vectors, vector, optimize=False)


def top_indices(scores, keys):
    if len(scores) <= K:
        candidates = np.arange(len(scores))
    else:
        cutoff = np.partition(scores, -K)[-K]
        candidates = np.flatnonzero(scores >= cutoff)
    order = np.lexsort((keys[candidates], -scores[candidates]))
    return candidates[order[:K]]


def exact(vectors, keys, query):
    return keys[top_indices(scores_for(vectors, query), keys)].tolist()


def dense_oracle(vectors, keys, query):
    scores = scores_for(vectors, query)
    top = np.lexsort((keys, -scores))[:K]
    if not len(top):
        return [], set(), False
    tie = set(keys[scores == scores[top[-1]]].tolist())
    expected = keys[top].tolist()
    return expected, tie, len(tie) > len(tie.intersection(expected))


def make_graph(keys, vectors):
    graph = Index(
        ndim=DIM,
        metric="cos",
        dtype="f32",
        connectivity=16,
        expansion_add=128,
        expansion_search=96,
    )
    graph.add(keys, vectors, threads=1)
    return graph


def graph_candidates(graphs, query, region):
    return [
        key
        for i in partitions(region)
        for key in graphs[i].search(query, count=K, threads=1).keys.tolist()
    ]


def rerank(vectors, query, candidates, groups, start_key, end_key):
    keys = np.array(
        sorted(
            {
                member
                for key in candidates
                for member in groups.get(key, (key,))
                if start_key <= member < end_key
            }
        ),
        dtype=np.int64,
    )
    return exact(vectors[keys], keys, query)


def create_fts(db, bounds, texts):
    db.executescript("""
        CREATE TABLE occurrence(id INTEGER PRIMARY KEY, region INTEGER NOT NULL, revision INTEGER);
        CREATE VIRTUAL TABLE search USING fts5(body);
    """)
    with db:
        db.executemany(
            "INSERT INTO occurrence VALUES (?, ?, 1)",
            (
                (i, region)
                for region in range(len(REGIONS))
                for i in range(bounds[region], bounds[region + 1])
            ),
        )
        db.executemany("INSERT INTO search(rowid, body) VALUES (?, ?)", enumerate(texts))


def lexical(db, terms, region):
    match = " OR ".join(f'"{term}"' for term in terms)
    rows = db.execute(
        """SELECT o.id FROM search JOIN occurrence AS o ON o.id=search.rowid
           WHERE search MATCH ? AND (? IS NULL OR o.region=?)
           ORDER BY search.rank, o.id LIMIT ?""",
        (match, region, region, K),
    )
    return [key for (key,) in rows]


def stats(samples, hits, oracle, start_key, end_key):
    recall, ordered = [], 0
    tie_membership, tie_order = 0, 0
    tie_probes = 0
    first_mismatch = None
    for actual, (truth, tied, crosses_cutoff) in zip(hits, oracle, strict=True):
        if len(actual) > K or len(set(actual)) != len(actual):
            raise AssertionError("invalid hit count or duplicate occurrence")
        if any(not start_key <= key < end_key for key in actual):
            raise AssertionError("filter violation")
        if truth:
            recall.append(len(set(actual).intersection(truth)) / len(truth))
        elif actual:
            raise AssertionError("unexpected hits outside the empty region")
        ordered += actual == truth
        if crosses_cutoff:
            tie_probes += 1
            expected_ties = [key for key in truth if key in tied]
            actual_ties = [key for key in actual if key in tied]
            tie_membership += set(actual_ties) == set(expected_ties)
            tie_order += actual_ties == expected_ties
        if actual != truth and first_mismatch is None:
            first_mismatch = {"expected": truth, "actual": actual}
    return {
        **timing(samples),
        "samples": len(samples),
        "recall_at_10": mean(recall) if recall else None,
        "ordered_matches": ordered,
        "cutoff_tie_probes": tie_probes,
        "cutoff_membership_matches": tie_membership,
        "cutoff_order_matches": tie_order,
        "first_mismatch": first_mismatch,
    }


def measure_workload(
    db,
    vectors,
    restricted_vectors,
    restricted_keys,
    bounds,
    region,
    graphs,
    groups,
    workload,
    encoded,
):
    lower, upper = bounds
    methods = {
        "exact": lambda q, terms: exact(restricted_vectors, restricted_keys, q),
        "fts": lambda q, terms: lexical(db, terms, region),
        "ann": lambda q, terms: rerank(
            vectors,
            q,
            graph_candidates(graphs, q, region),
            {},
            lower,
            upper,
        ),
        "ann_expand": lambda q, terms: rerank(
            vectors,
            q,
            graph_candidates(graphs, q, region),
            groups,
            lower,
            upper,
        ),
    }
    first_text, first_terms = workload[0]
    for search in methods.values():
        search(encoded[first_text], first_terms)
    observations = {method: ([], []) for method in methods}
    for text, terms in workload:
        for method, search in methods.items():
            start = perf_counter_ns()
            hits = search(encoded[text], terms)
            samples, outputs = observations[method]
            samples.append(elapsed(start))
            outputs.append(hits)
    return observations


def run_cases(db, vectors, keys, bounds, graphs, groups):
    ordinary = list(queries())
    mixed = [
        (f"{text} and {other_text}", (terms[0], other_terms[0]))
        for (text, terms), (other_text, other_terms) in zip(
            ordinary[:-3], ordinary[3:], strict=True
        )
    ]
    ties = [(TIE_TEXT, ("emergency timetable", "hill tram"))] * 24
    workloads = (
        ("all", {}, ordinary),
        ("frequent_region", {"region": 0}, ordinary),
        ("medium_region", {"region": 3}, ordinary),
        ("rare_region", {"region": 7}, ordinary),
        ("empty_region", {"region": EMPTY_REGION}, ordinary),
        ("mixed", {}, mixed),
        ("ties_all", {}, ties),
        ("ties_frequent", {"region": 0}, ties),
        ("ties_medium", {"region": 3}, ties),
        ("ties_rare", {"region": 7}, ties),
    )
    encoded = {}
    encoding_samples = []
    for _, _, workload in workloads:
        for text, _ in workload:
            if text not in encoded:
                start = perf_counter_ns()
                encoded[text] = encode(text)
                encoding_samples.append(elapsed(start))
    results = {}
    for name, filters, workload in workloads:
        region = select_region(filters)
        lower, upper = (
            (0, len(keys))
            if region is None
            else bounds[region : region + 2]
            if region < len(REGIONS)
            else (len(keys), len(keys))
        )
        restricted_vectors, restricted_keys = vectors[lower:upper], keys[lower:upper]
        oracle = [
            dense_oracle(restricted_vectors, restricted_keys, encoded[text]) for text, _ in workload
        ]
        if name.startswith("ties_") and not all(cutoff for _, _, cutoff in oracle):
            raise AssertionError(f"{name} did not straddle the cutoff")
        observations = measure_workload(
            db,
            vectors,
            restricted_vectors,
            restricted_keys,
            (lower, upper),
            region,
            graphs,
            groups,
            workload,
            encoded,
        )
        case = {
            "eligible": int(upper - lower),
            **{
                method: stats(samples, hits, oracle, lower, upper)
                for method, (samples, hits) in observations.items()
            },
        }
        fts = case["fts"]
        fts["dense_top_k_overlap"] = fts.pop("recall_at_10")
        fts["dense_top_k_order_matches"] = fts.pop("ordered_matches")
        fts["dense_cutoff_tie_probes"] = fts.pop("cutoff_tie_probes")
        fts["dense_cutoff_membership_matches"] = fts.pop("cutoff_membership_matches")
        fts["dense_cutoff_order_matches"] = fts.pop("cutoff_order_matches")
        fts["first_dense_top_k_difference"] = fts.pop("first_mismatch")
        if case["exact"]["ordered_matches"] != len(workload):
            raise AssertionError("exact scan disagreement")
        results[name] = case
    return results, {"unique_queries": len(encoded), **timing(encoding_samples)}


def sqlite_bytes(path):
    return sum(file.stat().st_size for file in path.parent.glob(f"{path.name}*"))


def fts_publish(writer, path, old_key, new_key):
    one = sqlite_bytes(path)
    with closing(sqlite3.connect(path)) as pinned:
        pinned.execute("BEGIN")
        pinned.execute("SELECT count(*) FROM occurrence").fetchone()
        start = perf_counter_ns()
        with writer:
            writer.execute("DELETE FROM search WHERE rowid = ?", (old_key,))
            writer.execute("DELETE FROM occurrence WHERE id = ?", (old_key,))
            writer.execute("INSERT INTO occurrence VALUES (?, 0, 2)", (new_key,))
            writer.execute("INSERT INTO search(rowid, body) VALUES (?, ?)", (new_key, REPLACEMENT))
        commit_ms = elapsed(start)
        with closing(sqlite3.connect(path)) as reader:
            if lexical(reader, ("xylophone exhibition",), 0) != [new_key]:
                raise AssertionError("FTS replacement not visible")
            if reader.execute("SELECT 1 FROM occurrence WHERE id=?", (old_key,)).fetchone():
                raise AssertionError("FTS replacement exposed the old occurrence")
        visibility_ms = elapsed(start)
        if not pinned.execute("SELECT 1 FROM occurrence WHERE id=?", (old_key,)).fetchone():
            raise AssertionError("FTS reader failed to pin the old snapshot")
        overlap = sqlite_bytes(path)
    return {
        "commit_ms": commit_ms,
        "first_verified_read_ms": visibility_ms,
        "steady_bytes": one,
        "overlap_bytes": overlap,
    }


def save_exact(path, keys, vectors):
    np.savez(path, keys=keys, vectors=vectors)


def dense_publish(root, mode, keys, vectors, bounds, graphs, old_key, new_key, query):
    directory = root / mode
    directory.mkdir()
    path = directory / "pointer.db"
    suffix = ".npz" if mode == "exact" else ".ann"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE current(part INTEGER PRIMARY KEY, path TEXT NOT NULL)")
        start = perf_counter_ns()
        for region in range(len(REGIONS)):
            target = directory / f"{region}-1{suffix}"
            part = slice(*bounds[region : region + 2])
            if mode == "exact":
                save_exact(target, keys[part], vectors[part])
            else:
                graphs[region].save(str(target))
            db.execute("INSERT INTO current VALUES (?, ?)", (region, target.name))
        db.commit()
        initial_persist_ms = elapsed(start)
        steady = sum(file.stat().st_size for file in directory.iterdir())
        part_end = bounds[1]
        target = directory / f"0-2{suffix}"
        start = perf_counter_ns()
        new_keys = np.r_[keys[:old_key], keys[old_key + 1 : part_end], np.uint64(new_key)]
        new_vectors = np.vstack((vectors[:old_key], vectors[old_key + 1 : part_end], query))
        graph = make_graph(new_keys, new_vectors) if mode == "ann" else None
        rebuild_ms = elapsed(start)
        if graph is None:
            save_exact(target, new_keys, new_vectors)
        else:
            graph.save(str(target))
        stage_ms = elapsed(start) - rebuild_ms
        with db:
            db.execute("UPDATE current SET path=? WHERE part=0", (target.name,))
        commit_ms = elapsed(start) - rebuild_ms - stage_ms
        with closing(sqlite3.connect(path)) as reader:
            row = reader.execute("SELECT path FROM current WHERE part=0").fetchone()
            ready_file = directory / row[0]
            if graph is None:
                with np.load(ready_file, allow_pickle=False) as rebuilt:
                    visible = exact(rebuilt["vectors"], rebuilt["keys"], query)
                    retired = old_key in rebuilt["keys"]
            else:
                refreshed = Index.restore(str(ready_file), view=True)
                visible = refreshed.search(query, count=K, threads=1).keys.tolist()
                retired = old_key in refreshed
            if not visible or visible[0] != new_key or retired:
                raise AssertionError(f"{mode} replacement visibility disagreement")
        visibility_ms = elapsed(start)
        overlap = sum(file.stat().st_size for file in directory.iterdir())
    return {
        "initial_save_and_commit_ms": initial_persist_ms,
        "rebuild_largest_region_ms": rebuild_ms,
        "stage_ms": stage_ms,
        "commit_ms": commit_ms,
        "first_verified_read_ms": visibility_ms,
        "steady_bytes": steady,
        "overlap_bytes": overlap,
    }


def run(size, root):
    report = {
        "size": size,
        "dimension": DIM,
        "seed": SEED,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "usearch": usearch.__version__,
        "numpy": np.__version__,
        "gates": {"minimum_recall_at_10": RECALL_GATE, "minimum_p95_speedup": SPEEDUP_GATE},
    }
    memory = report["rss"] = {}
    with sampled_peak() as memory["fixture"]:
        start = perf_counter_ns()
        bounds, texts = fixture(size)
        report["fixture_generation_ms"] = elapsed(start)
        keys = np.arange(size, dtype=np.uint64)
        start = perf_counter_ns()
        vectors = np.empty((size, DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            vectors[i] = encode(text)
        report["document_encoding_ms"] = elapsed(start)
    with sampled_peak() as memory["tie_group_build"]:
        start = perf_counter_ns()
        groups = duplicate_groups(vectors)
        report["tie_group_build_ms"] = elapsed(start)
        report["duplicate_occurrences"] = len(groups)
    path = root / "fts.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        with sampled_peak() as memory["fts_build"]:
            start = perf_counter_ns()
            create_fts(db, bounds, texts)
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            report["fts_build_with_checkpoint_ms"] = elapsed(start)
        del texts
        with sampled_peak() as memory["ann_build"]:
            start = perf_counter_ns()
            graphs = {
                region: make_graph(keys[slice(*part)], vectors[slice(*part)])
                for region, part in enumerate(zip(bounds[:-1], bounds[1:], strict=True))
            }
            report["ann_build_ms"] = elapsed(start)
        with sampled_peak() as memory["query"]:
            report["slices"], report["query_encoding"] = run_cases(
                db,
                vectors,
                keys,
                bounds,
                graphs,
                groups,
            )
        old_key = int(bounds[0]) + 30
        new_key = size
        start = perf_counter_ns()
        replacement = encode(REPLACEMENT)
        report["replacement_encoding_ms"] = elapsed(start)
        publication = report["publication"] = {}
        with sampled_peak() as memory["fts_publication"]:
            publication["fts"] = fts_publish(db, path, old_key, new_key)
        for mode in ("exact", "ann"):
            with sampled_peak() as memory[f"{mode}_publication"]:
                publication[mode] = dense_publish(
                    root,
                    mode,
                    keys,
                    vectors,
                    bounds,
                    graphs,
                    old_key,
                    new_key,
                    replacement,
                )
    rejects = report["unsupported_filters"] = {}
    for name, filters in (
        ("region_set", {"region": [0, 1]}),
        ("region_range", {"region": {"gte": 0}}),
        ("source_type", {"source_type": "runbook"}),
        ("region_and_revision", {"region": 0, "revision": 1}),
        ("grants", {"grants": ["public"]}),
    ):
        try:
            select_region(filters)
        except ValueError as error:
            rejects[name] = str(error)
        else:
            raise AssertionError(f"unexpected supported filter: {name}")
    for mode in ("ann", "ann_expand"):
        for case in report["slices"].values():
            backend = case[mode]
            if backend["recall_at_10"] is None:
                continue
            speedup = 1 - backend["p95_ms"] / case["exact"]["p95_ms"]
            backend["p95_speedup"] = speedup
            backend["passes_gates"] = (
                backend["recall_at_10"] >= RECALL_GATE
                and speedup >= SPEEDUP_GATE
                and backend["cutoff_order_matches"] == backend["cutoff_tie_probes"]
            )
    report["ann_qualified"] = {
        mode: all(case[mode].get("passes_gates", True) for case in report["slices"].values())
        for mode in ("ann", "ann_expand")
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", type=int, choices=(10_000, 100_000))
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        print(json.dumps(run(args.size, Path(directory)), indent=2))
