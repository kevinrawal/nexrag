"""Run the public mixed quality corpus using only local NexRAG APIs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from nexrag.v1 import NexRAG, RetrievalResult, SQLiteIndexProfile
from nexrag.v1.citation_eval import evaluate_citations
from nexrag.v1.evaluation import Case, Observation, Thresholds, evaluate
from nexrag.v1.generation import Answer, Citation, Claim

TOKEN = re.compile(r"[a-z0-9]+")
DIMENSIONS = 128


class HashEncoder:
    """Tiny deterministic word/bigram encoder for offline API-path comparison."""

    revision = "quality-hash-v1"

    def encode(self, text: str) -> tuple[float, ...]:
        words = TOKEN.findall(text.lower())
        values = [0.0] * DIMENSIONS
        for feature in (*words, *(f"{a} {b}" for a, b in zip(words, words[1:], strict=False))):
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % DIMENSIONS
            values[index] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(math.fsum(value * value for value in values))
        return tuple(value / norm for value in values) if norm else tuple(values)


def load_fixture(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if type(data) is not dict or data.get("version") != 1:
        raise ValueError("Expected a version 1 quality corpus.")
    return data


def _citation_metrics(data: dict[str, Any], evidence_by_ref: dict[str, Any]) -> dict[str, Any]:
    supported = evaluated = invalid = expected = correct = 0
    judge_exceptions = invalid_judge_returns = 0
    rows = []
    for item in data["citations"]:
        source_evidence = tuple(evidence_by_ref[ref] for ref in item["evidence_ids"])
        answer_text = item["claim"]
        answer = Answer(
            "ok",
            item["id"],
            answer_text,
            tuple(Citation(i + 1, ev) for i, ev in enumerate(source_evidence)),
            (Claim(0, len(answer_text), tuple(range(1, len(source_evidence) + 1))),),
        )
        mode = item.get("judge_mode", "substring")

        def judge(claim: str, passages: tuple[str, ...], selected_mode: str = mode) -> bool:
            if selected_mode == "raise":
                raise RuntimeError("fixture judge failure")
            if selected_mode == "non_boolean":
                return "yes"  # type: ignore[return-value]
            return any(claim.casefold() in passage.casefold() for passage in passages)

        result = evaluate_citations(answer, judge)
        is_evaluated = result.evaluated == 1
        actual = result.supported_fraction == 1.0 if is_evaluated else None
        supported += result.supported
        evaluated += result.evaluated
        invalid += result.invalid
        judge_exceptions += result.invalid if mode == "raise" else 0
        invalid_judge_returns += result.invalid if mode == "non_boolean" else 0
        if actual is not None:
            expected += 1
            correct += actual is item["expected_supported"]
        rows.append(
            {
                "id": item["id"],
                "expected_supported": item["expected_supported"],
                "cited_evidence_count": len(set(item["evidence_ids"])),
                "supported_fraction": result.supported_fraction,
                "evaluated": result.evaluated,
                "invalid": result.invalid,
            }
        )
    return {
        "supported_fraction": supported / evaluated if evaluated else None,
        "evaluated": evaluated,
        "invalid": invalid,
        "judge_exceptions": judge_exceptions,
        "invalid_judge_returns": invalid_judge_returns,
        "fixture_expected_outcomes": correct / expected if expected else None,
        "rows": rows,
    }


def _calibrate(engine: NexRAG, encoder: HashEncoder, data: dict[str, Any]) -> dict[str, Any]:
    calibration = data["dense_calibration"]
    if not isinstance(calibration, list) or not calibration:
        raise ValueError("Expected a nonempty list for dense calibration.")
    negatives = [*calibration, *data.get("transit_no_answer", [])]
    examples = [*negatives, *data["cases"]]
    if (
        any(item["relevant_ids"] != [] for item in negatives)
        or len({item["id"] for item in examples}) != len(examples)
        or len({tuple(TOKEN.findall(item["query"].lower())) for item in examples}) != len(examples)
    ):
        raise ValueError("Use separate, distinct no-answer examples for dense calibration.")
    scores = {}
    for item in calibration:
        result = engine.search_indexed(item["query"], encoder=encoder, top_k=1).result
        if len(result.evidence) != 1 or not math.isfinite(result.evidence[0].score):
            raise ValueError("Dense calibration requires a finite top score for each case.")
        scores[item["id"]] = result.evidence[0].score
    return {
        "calibration_scores": scores,
        "cutoff": max(scores.values()),
        "rule": "retain all hits only when top score > maximum calibration score",
    }


def run(data: dict[str, Any], top_k: int) -> dict[str, Any]:
    thresholds_data = dict(data["thresholds"])
    min_citation_support = thresholds_data.pop("min_citation_support", None)
    thresholds = Thresholds(**thresholds_data)
    cases = tuple(
        Case(item["id"], item["query"], frozenset(item["relevant_ids"])) for item in data["cases"]
    )
    labels: dict[tuple[str, str], str] = {}
    evidence_by_ref: dict[str, Any] = {}
    profile = (
        SQLiteIndexProfile("quality", HashEncoder.revision, DIMENSIONS)
        if "dense_calibration" in data
        else None
    )
    with (
        tempfile.TemporaryDirectory(prefix="nexrag-quality-") as scratch,
        NexRAG(
            database=Path(scratch) / "catalog.db",
            index_profile=profile,
        ) as engine,
    ):
        receipts: dict[str, tuple[str, str]] = {}
        latest: dict[str, dict[str, str]] = {}
        for document in data["documents"]:
            if document["id"] not in receipts:
                receipt = engine.ingest(
                    document["text"],
                    source=document["id"],
                    operation_key=f"quality-ingest-{document['id']}",
                )
                receipts[document["id"]] = (receipt.document_id, receipt.active_revision or "")
            else:
                doc_id, prior_revision = receipts[document["id"]]
                updated = engine.update(
                    doc_id,
                    document["text"],
                    expected_revision=prior_revision,
                    operation_key=f"quality-update-{document['id']}-{document['revision']}",
                )
                labels[(updated.document_id, updated.active_revision or "")] = (
                    f"{document['id']}@{document['revision']}"
                )
                receipts[document["id"]] = (updated.document_id, updated.active_revision or "")
            doc_id, revision = receipts[document["id"]]
            labels[(doc_id, revision)] = f"{document['id']}@{document['revision']}"
            latest[document["id"]] = document

        for item in data["citations"]:
            for ref in dict.fromkeys(item["evidence_ids"]):
                try:
                    identity, revision_name = ref.rsplit("@", 1)
                    doc_id, revision = receipts[identity]
                    document = latest[identity]
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"Citation references unknown evidence: {ref}") from exc
                if document["revision"] != revision_name:
                    raise ValueError(f"Citation references noncurrent revision: {ref}")
                result = engine.search_exact(
                    document["text"],
                    strategy="lexical",
                    document_ids=frozenset({doc_id}),
                    top_k=100,
                ).result
                match = next(
                    (
                        ev
                        for ev in result.evidence
                        if ev.document_id == doc_id and ev.revision == revision
                    ),
                    None,
                )
                if match is None:
                    raise ValueError(f"Citation evidence is absent from active catalog: {ref}")
                evidence_by_ref[ref] = match

        encoder = HashEncoder()
        policy = None
        indexed: tuple[str, ...] = ()
        if profile is not None:
            engine.build_index(encoder)
            policy = _calibrate(engine, encoder, data)
            indexed = ("indexed-lexical", "indexed-dense", "indexed-dense-policy")

        def measure(strategy: str, cases: tuple[Case, ...], *, gate: bool) -> dict[str, Any]:
            hits: dict[str, list[dict[str, Any]]] = {}

            def search(query: str, limit: int, selected_strategy: str = strategy) -> Observation:
                if selected_strategy == "bm25":
                    result = engine.retrieve(query, top_k=limit)
                elif selected_strategy.startswith("indexed-"):
                    result = engine.search_indexed(
                        query,
                        strategy="lexical" if selected_strategy == "indexed-lexical" else "dense",
                        encoder=encoder,
                        top_k=limit,
                    ).result
                else:
                    ranked = engine.search_exact(
                        query,
                        strategy="lexical" if selected_strategy == "exact-lexical" else "hybrid",
                        encoder=encoder,
                        top_k=limit,
                    )
                    result = ranked.result
                evidence_items = []
                if len(result.evidence) > limit:
                    raise ValueError("Too many results.")
                for item in result.evidence:
                    if not math.isfinite(item.score):
                        raise ValueError("Expected a finite evidence score.")
                    try:
                        label = labels[(item.document_id, item.revision)]
                    except KeyError as exc:
                        raise ValueError(
                            "Retriever returned evidence outside the labeled corpus."
                        ) from exc
                    evidence_items.append(replace(item, document_id=label))
                evidence = tuple(evidence_items)
                if (
                    selected_strategy == "indexed-dense-policy"
                    and policy is not None
                    and evidence
                    and evidence[0].score <= policy["cutoff"]
                ):
                    evidence = ()
                hits[query] = [
                    {"label": ev.document_id, "position": ev.position, "score": ev.score}
                    for ev in evidence
                ]
                return Observation(RetrievalResult(evidence, result.trace_id), 0.0)

            report = evaluate(cases, search, top_k=top_k)
            summary: dict[str, Any] = {
                "recall_at_k": report.recall_at_k,
                "abstention_accuracy": report.abstention_accuracy,
                "p95_latency_ms": report.p95_latency_ms,
                "total_cost_usd": report.total_cost_usd,
                "invalid_rate": report.invalid_rate,
                "false_abstentions": [
                    case.id
                    for case, row in zip(cases, report.rows, strict=True)
                    if row.valid and case.relevant_ids and not hits[case.query]
                ],
                "rows": [
                    {
                        "case_id": row.case_id,
                        "relevant_ids": sorted(case.relevant_ids),
                        "hits": hits[case.query] if row.valid else None,
                        "recall": row.recall,
                        "correct_abstention": row.correct_abstention,
                        "latency_ms": row.latency_ms,
                        "valid": row.valid,
                    }
                    for case, row in zip(cases, report.rows, strict=True)
                ],
            }
            if gate:
                summary["failures"] = thresholds.failures(report)
            return summary

        reports = {
            name: measure(name, cases, gate=True)
            for name in ("bm25", "exact-lexical", "exact-hybrid", *indexed)
        }
        diagnostic = tuple(
            Case(item["id"], item["query"], frozenset())
            for item in data.get("transit_no_answer", [])
        )
        transit = (
            {name: measure(name, diagnostic, gate=False) for name in indexed} if diagnostic else {}
        )

    citations = _citation_metrics(data, evidence_by_ref)
    citation_gate_failed = min_citation_support is not None and (
        citations["supported_fraction"] is None
        or citations["supported_fraction"] < min_citation_support
    )
    return {
        "fixture_version": data["version"],
        "document_count": len(data["documents"]),
        "case_count": len(cases),
        "top_k": top_k,
        "encoder": {
            "revision": HashEncoder.revision,
            "dimensions": DIMENSIONS,
            "tokenizer": "Python regex [a-z0-9]+; signed hashed unigrams and bigrams",
        },
        "cost": {
            "known": True,
            "total_usd": 0.0,
            "note": "offline CPU/local catalog; no provider calls",
        },
        "retrieval": reports,
        "dense_policy": policy,
        "transit_no_answer_diagnostic": transit,
        "citations": citations,
        "thresholds": {
            **asdict(thresholds),
            "min_citation_support": min_citation_support,
        },
        "citation_threshold_failure": citation_gate_failed,
        "randomized_latency_is_gating": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "examples" / "quality_corpus.json",
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    try:
        report = run(load_fixture(args.fixture), args.top_k)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    failed = report["citation_threshold_failure"] or any(
        item["failures"] for item in report["retrieval"].values()
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
