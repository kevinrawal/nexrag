"""Reproducible retrieval evaluation over labeled queries."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from statistics import mean

from .contracts import Evidence, RetrievalResult

_MAX_CASES = 1000


@dataclass(frozen=True, slots=True)
class Case:
    id: str
    query: str = field(repr=False)
    relevant_ids: frozenset[str] = field(repr=False)


@dataclass(frozen=True, slots=True)
class Observation:
    result: RetrievalResult
    cost_usd: float | None = None


@dataclass(frozen=True, slots=True)
class Row:
    case_id: str
    recall: float | None
    correct_abstention: bool | None
    latency_ms: float
    cost_usd: float | None
    valid: bool


@dataclass(frozen=True, slots=True)
class Report:
    rows: tuple[Row, ...]
    recall_at_k: float | None
    abstention_accuracy: float | None
    p95_latency_ms: float
    total_cost_usd: float | None
    invalid_rate: float


@dataclass(frozen=True, slots=True)
class Thresholds:
    min_recall_at_k: float | None = None
    min_abstention_accuracy: float | None = None
    max_p95_latency_ms: float | None = None
    max_total_cost_usd: float | None = None
    max_invalid_rate: float = 0.0

    def __post_init__(self) -> None:
        fractions = (self.min_recall_at_k, self.min_abstention_accuracy, self.max_invalid_rate)
        limits = (self.max_p95_latency_ms, self.max_total_cost_usd)
        for value in fractions:
            if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError("Use finite metric fractions between zero and one.")
        for value in limits:
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("Use finite nonnegative latency and cost limits.")

    def failures(self, report: Report) -> tuple[str, ...]:
        """A required metric with no qualifying data fails its gate."""
        failures = []
        for label, value, threshold in (
            ("recall_at_k", report.recall_at_k, self.min_recall_at_k),
            ("abstention_accuracy", report.abstention_accuracy, self.min_abstention_accuracy),
        ):
            if threshold is not None and (value is None or value < threshold):
                failures.append(label)
        for label, value, threshold in (
            ("p95_latency_ms", report.p95_latency_ms, self.max_p95_latency_ms),
            ("total_cost_usd", report.total_cost_usd, self.max_total_cost_usd),
            ("invalid_rate", report.invalid_rate, self.max_invalid_rate),
        ):
            if threshold is not None and (value is None or value > threshold):
                failures.append(label)
        return tuple(failures)


def evaluate(
    cases: Sequence[Case],
    retrieve: Callable[[str, int], Observation],
    *,
    top_k: int,
) -> Report:
    """Measure document recall for labeled cases and abstention on no-answer cases."""
    if type(top_k) is not int or not 1 <= top_k <= 100:
        raise ValueError("top_k must be between 1 and 100.")
    if not 1 <= len(cases) <= _MAX_CASES:
        raise ValueError(f"Provide between 1 and {_MAX_CASES} labeled cases.")
    dataset = tuple(cases)
    if len({case.id for case in dataset}) != len(dataset):
        raise ValueError("Provide distinct case IDs.")

    rows: list[Row] = []
    for case in dataset:
        start = time.perf_counter()
        try:
            observation = retrieve(case.query, top_k)
            if (
                type(observation) is not Observation
                or type(observation.result) is not RetrievalResult
            ):
                raise ValueError("Expected a typed retrieval observation.")
            evidence = observation.result.evidence
            if type(evidence) is not tuple or any(type(item) is not Evidence for item in evidence):
                raise ValueError("Expected immutable evidence from the provider.")
            if len(evidence) > top_k:
                raise ValueError("Provider exceeded the requested result limit.")
            cost = observation.cost_usd
            if cost is not None and (not math.isfinite(cost) or cost < 0):
                raise ValueError("Expected nonnegative finite cost.")
        except Exception:
            elapsed_ms = (time.perf_counter() - start) * 1000
            rows.append(Row(case.id, None, None, elapsed_ms, None, False))
            continue
        elapsed_ms = (time.perf_counter() - start) * 1000
        if case.relevant_ids:
            retrieved = {item.document_id for item in evidence}
            recall = len(retrieved & case.relevant_ids) / len(case.relevant_ids)
            rows.append(Row(case.id, recall, None, elapsed_ms, cost, True))
        else:
            rows.append(Row(case.id, None, not evidence, elapsed_ms, cost, True))

    recalls = [row.recall for row in rows if row.recall is not None]
    abstentions = [row.correct_abstention for row in rows if row.correct_abstention is not None]
    costs = [row.cost_usd for row in rows if row.cost_usd is not None]
    latencies = sorted(row.latency_ms for row in rows)
    return Report(
        tuple(rows),
        mean(recalls) if recalls else None,
        mean(abstentions) if abstentions else None,
        latencies[math.ceil(len(latencies) * 0.95) - 1],
        math.fsum(costs) if len(costs) == len(rows) else None,
        sum(not row.valid for row in rows) / len(rows),
    )
