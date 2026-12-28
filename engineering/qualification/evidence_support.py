"""Compare candidate release policies on the same indexed retrievals."""

from __future__ import annotations

import json
import math
import re
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Literal

from engineering.qualification.offline_quality import DIMENSIONS, HashEncoder, load_fixture

from nexrag.exceptions import NexRAGError
from nexrag.v1 import NexRAG, SQLiteIndexProfile

HERE = Path(__file__).resolve().parent
NOTICE = re.compile(r"(.+) on (\d{4}-\d{2}-\d{2}) is (\d+) ([A-Za-z]+)\.")


@dataclass(frozen=True)
class Claim:
    subject: str
    day: str | None
    amount: int
    unit: str


@dataclass(frozen=True)
class Probe:
    group: str
    expected: str | None
    question: str
    claim: Claim


def fixture() -> tuple[list[dict[str, str]], list[Probe]]:
    base = load_fixture(HERE.parents[1] / "examples" / "quality_corpus.json")
    data = json.loads((HERE / "evidence_pairs.json").read_text())
    documents = base["documents"] + [
        dict(id=name, revision=revision, text=text) for name, revision, text in data["documents"]
    ]
    probes = [
        Probe(group, label, question, Claim(*fields))
        for group, expected, positive, negative in data["pairs"]
        for label, (question, *fields) in ((expected, positive), (None, negative))
    ]
    for prior in base["transit_no_answer"]:
        candidate = data["prior_candidates"][prior["id"]]
        probes.append(Probe("prior", None, prior["query"], Claim(*candidate)))
    return documents, probes


def supports(claim: Claim, passages: list[str]) -> bool:
    """The caller supplies only currently active evidence. Never join partial facts."""
    if claim.day is not None:
        date.fromisoformat(claim.day)
    for text in passages:
        match = NOTICE.fullmatch(text)
        if match:
            subject, day, amount, unit = match.groups()
            date.fromisoformat(day)
            if claim == Claim(subject, day, int(amount), unit):
                return True
    return False


def observe(
    engine: NexRAG,
    strategy: Literal["dense", "lexical"],
    encoder: HashEncoder,
    active: dict[tuple[str, str], str],
    probe: Probe,
) -> dict[str, Any]:
    row: dict[str, Any] = dict(
        group=probe.group,
        query=probe.question,
        expected=probe.expected,
        candidate=vars(probe.claim),
        hits=None,
        raw=None,
        checked=None,
        raw_ns=None,
        check_ns=None,
    )
    start = perf_counter_ns()
    try:
        evidence = engine.search_indexed(
            probe.question, strategy=strategy, encoder=encoder, top_k=5
        ).result.evidence
        if len(evidence) > 5 or any(not math.isfinite(item.score) for item in evidence):
            raise ValueError("Invalid indexed result")
        hits: list[dict[str, Any]] = [
            dict(label=active[(item.document_id, item.revision)], text=item.text, score=item.score)
            for item in evidence
        ]
        row.update(hits=hits, raw=bool(hits))
    except (ValueError, KeyError, RuntimeError, NexRAGError) as exc:
        row["retrieval_error"] = str(exc)
        return row
    finally:
        row["raw_ns"] = perf_counter_ns() - start
    start = perf_counter_ns()
    try:
        row["checked"] = supports(probe.claim, [hit["text"] for hit in hits])
    except ValueError as exc:
        row["judge_error"] = str(exc)
    finally:
        row["check_ns"] = perf_counter_ns() - start
    return row


def p95(samples: list[int]) -> float | None:
    if not samples:
        return None
    return sorted(samples)[math.ceil(0.95 * len(samples)) - 1] / 1e6


def summarize(rows: list[dict[str, Any]], policy: str) -> dict[str, Any]:
    positives = sum(row["expected"] is not None for row in rows)
    retrieved = supported = unsupported = missed = invalid = judge = 0
    times = []
    checks = []
    for row in rows:
        times.append(row["raw_ns"])
        if row["hits"] is None:
            invalid += 1
            continue
        if policy == "checked":
            checks.append(row["check_ns"])
            times[-1] += row["check_ns"]
        found = any(hit["label"] == row["expected"] for hit in row["hits"])
        retrieved += found
        if row[policy] is None:
            judge += 1
        elif row[policy]:
            supported += found
            unsupported += not found
        elif row["expected"]:
            missed += 1
    return dict(
        n=len(rows),
        positive=positives,
        recall_at_5=retrieved / positives if positives else None,
        supported=supported,
        unsupported=unsupported,
        false_abstentions=missed,
        invalid_retrieval=invalid,
        invalid_judge=judge if policy == "checked" else None,
        p95_ms=p95(times),
        judge_p95_ms=p95(checks),
        provider_usd=0,
        passed=not (invalid or judge or unsupported)
        and retrieved >= 0.8 * positives
        and supported >= 0.8 * positives
        and missed <= 0.2 * positives,
    )


def run() -> dict[str, Any]:
    docs, probes = fixture()
    encoder = HashEncoder()
    profile = SQLiteIndexProfile("support", encoder.revision, DIMENSIONS)
    reports: dict[str, Any] = {}
    with (
        tempfile.TemporaryDirectory() as scratch,
        NexRAG(database=Path(scratch) / "catalog.db", index_profile=profile) as engine,
    ):
        latest: dict[str, tuple[str, str]] = {}
        active: dict[tuple[str, str], str] = {}
        for doc in docs:
            name = doc["id"]
            label = name + "@" + doc["revision"]
            if name in latest:
                key = latest[name]
                del active[key]
                receipt = engine.update(
                    key[0], doc["text"], expected_revision=key[1], operation_key=label
                )
            else:
                receipt = engine.ingest(doc["text"], source=name, operation_key=label)
            latest[name] = (receipt.document_id, receipt.active_revision or "")
            active[latest[name]] = label
        engine.build_index(encoder)
        strategies: tuple[Literal["lexical", "dense"], ...] = ("lexical", "dense")
        for strategy in strategies:
            rows = [observe(engine, strategy, encoder, active, p) for p in probes]
            groups = {
                group: [r for r in rows if r["group"] == group]
                for group in sorted({p.group for p in probes})
            }
            groups["fresh"] = [r for r in rows if r["group"] != "prior"]
            summary = {
                policy: {group: summarize(items, policy) for group, items in groups.items()}
                for policy in ("raw", "checked")
            }
            reports[strategy] = dict(
                rows=rows,
                summary=summary,
                passed={
                    policy: all(metrics[g]["passed"] for g in ("fresh", "prior"))
                    for policy, metrics in summary.items()
                },
            )
    return reports


if __name__ == "__main__":
    report = run()
    print(json.dumps(report, indent=2))
    raise SystemExit(int(not all(item["passed"]["checked"] for item in report.values())))
