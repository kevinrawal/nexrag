"""Compare retrieval limits on a local, versioned public fixture."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from nexrag.exceptions import NexRAGError

from ._clients import NexRAG
from .contracts import RetrievalResult
from .evaluation import Case, Observation, Report, Thresholds, evaluate


def _fixture(path: Path) -> tuple[dict[str, str], tuple[Case, ...], Thresholds]:
    with path.open("rb") as stream:
        raw = stream.read(1_048_577)
    if len(raw) > 1_048_576:
        raise ValueError("Fixture exceeds one MiB.")
    data = json.loads(raw)
    if (
        type(data) is not dict
        or set(data) != {"version", "documents", "cases", "thresholds"}
        or type(data["version"]) is not int
        or data["version"] != 1
    ):
        raise ValueError("Select a version 1 evaluation fixture.")
    docs: dict[str, str] = {}
    for item in data["documents"]:
        label, content = item["id"], item["text"]
        if type(label) is not str or not label.strip() or label in docs or type(content) is not str:
            raise ValueError("Require distinct document labels and text.")
        docs[label] = content
    cases = tuple(
        Case(item["id"], item["query"], frozenset(item["relevant_ids"])) for item in data["cases"]
    )
    if any(
        type(case.id) is not str
        or not case.id.strip()
        or type(case.query) is not str
        or not case.query.strip()
        or not case.relevant_ids <= docs.keys()
        for case in cases
    ):
        raise ValueError("Case labels, queries and document references must be valid.")
    return docs, cases, Thresholds(**data["thresholds"])


def _summary(report: Report, thresholds: Thresholds, explain: bool) -> dict[str, Any]:
    result = asdict(report)
    if not explain:
        del result["rows"]
    result["failures"] = thresholds.failures(report)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare exact local retrieval on a labeled fixture."
    )
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--baseline-top-k", type=int, default=1)
    parser.add_argument("--candidate-top-k", type=int, default=5)
    parser.add_argument("--explain", action="store_true", help="Include per-case metrics.")
    args = parser.parse_args()
    try:
        documents, cases, thresholds = _fixture(args.fixture)
        with NexRAG() as engine:
            labels = {engine.ingest(content).document_id: key for key, content in documents.items()}

            def search(query: str, limit: int) -> Observation:
                result = engine.retrieve(query, top_k=limit)
                evidence = tuple(
                    replace(item, document_id=labels[item.document_id]) for item in result.evidence
                )
                return Observation(RetrievalResult(evidence, result.trace_id), 0.0)

            baseline = evaluate(cases, search, top_k=args.baseline_top_k)
            candidate = evaluate(cases, search, top_k=args.candidate_top_k)
    except (NexRAGError, OSError, KeyError, TypeError, ValueError):
        parser.error("Select a readable version 1 fixture and valid result limits.")

    print(
        json.dumps(
            {
                "baseline": _summary(baseline, thresholds, args.explain),
                "candidate": _summary(candidate, thresholds, args.explain),
            },
            indent=2,
        )
    )
    return 1 if thresholds.failures(candidate) else 0


if __name__ == "__main__":
    raise SystemExit(main())
