"""Evaluate claim support independently from citation ID validation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from statistics import mean

from .generation import Answer, Claim


@dataclass(frozen=True, slots=True)
class CitationReport:
    supported_fraction: float | None
    supported: int
    evaluated: int
    invalid: int


def _claim_valid(claim: Claim, text: str) -> bool:
    return (
        type(claim) is Claim
        and type(claim.start) is int
        and type(claim.end) is int
        and 0 <= claim.start < claim.end <= len(text)
        and type(claim.citations) is tuple
        and bool(claim.citations)
        and all(type(value) is int and value > 0 for value in claim.citations)
    )


def evaluate_citations(
    answer: Answer,
    judge: Callable[[str, tuple[str, ...]], bool],
    *,
    max_claims: int = 100,
) -> CitationReport:
    """Run an explicitly supplied local or host-approved judge against cited passages."""
    if type(max_claims) is not int or not 1 <= max_claims <= 100:
        raise ValueError("Choose a claim cap between 1 and 100.")
    if answer.status != "ok":
        return CitationReport(None, 0, 0, 0)
    if not answer.claims or len(answer.claims) > max_claims:
        return CitationReport(None, 0, 0, max(1, len(answer.claims)))
    passages = {citation.id: citation.evidence.text for citation in answer.citations}
    if len(passages) != len(answer.citations):
        return CitationReport(None, 0, 0, len(answer.claims))
    outcomes: list[bool] = []
    invalid = 0
    previous_end = 0
    for claim in answer.claims:
        if not _claim_valid(claim, answer.text) or claim.start < previous_end:
            invalid += 1
            continue
        previous_end = claim.end
        try:
            content = tuple(passages[identity] for identity in claim.citations)
            if (
                len(answer.text[claim.start : claim.end]) + sum(len(part) for part in content)
                > 65_536
            ):
                raise ValueError("Claim and evidence exceed the judge input budget.")
            supported = judge(answer.text[claim.start : claim.end], content)
            if type(supported) is not bool:
                raise ValueError("Expected a boolean support judgment.")
        except Exception:
            invalid += 1
        else:
            outcomes.append(supported)
    return CitationReport(
        mean(outcomes) if outcomes else None, sum(outcomes), len(outcomes), invalid
    )
