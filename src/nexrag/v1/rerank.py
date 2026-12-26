"""Apply an explicit disclosure boundary before reranking selected evidence."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Protocol

from .access import AccessDeniedError
from .contracts import CapacityError, Evidence, RetrievalResult
from .generation import _clean
from .state import ScopeChangedError


@dataclass(frozen=True, slots=True)
class Passage:
    id: int
    text: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class Payload:
    question: str = field(repr=False)
    passages: tuple[Passage, ...] = field(repr=False)


@dataclass(frozen=True, slots=True)
class Score:
    id: int
    value: float


class Reranker(Protocol):
    async def rank(self, payload: Payload) -> tuple[Score, ...]: ...


@dataclass(frozen=True, slots=True)
class Disclosure:
    """Host approval bound to the selected destination and evidence snapshot."""

    sanitize: Callable[[str], str]
    approve: Callable[[Payload], Awaitable[bool]]
    fresh: Callable[[tuple[Evidence, ...]], Awaitable[bool]]


async def rerank(
    query: str,
    result: RetrievalResult,
    provider: Reranker,
    *,
    disclosure: Disclosure,
    deadline_seconds: float = 3.0,
) -> RetrievalResult:
    """Send only approved text and ephemeral numeric IDs to a trusted destination."""
    if type(query) is not str or not query.strip() or len(query) > 4096:
        raise ValueError("Use a nonblank query up to 4096 code points.")
    if not math.isfinite(deadline_seconds) or not 0 < deadline_seconds <= 60:
        raise ValueError("Use a positive finite deadline up to 60 seconds.")
    evidence = result.evidence
    if not evidence:
        return result
    if len(evidence) > 100:
        raise CapacityError("Reranking accepts up to 100 passages.")
    if sum(len(item.text) for item in evidence) > 65_536:
        raise CapacityError("Reranking accepts up to 65,536 input code points.")

    def sanitize(value: str) -> str:
        filtered = disclosure.sanitize(value)
        if type(filtered) is not str or len(filtered) > 65_536:
            raise AccessDeniedError()
        output = _clean(filtered)
        if not output.strip():
            raise AccessDeniedError()
        return output

    async with asyncio.timeout(deadline_seconds):
        if await disclosure.fresh(evidence) is not True:
            raise ScopeChangedError("Reranking evidence is stale.")
        payload = Payload(
            sanitize(query),
            tuple(Passage(i, sanitize(item.text)) for i, item in enumerate(evidence)),
        )
        if (
            sum(len(item.text.encode()) for item in payload.passages)
            + len(payload.question.encode())
            > 262_144
        ):
            raise CapacityError("Sanitized reranking payload exceeds 256 KiB.")
        if await disclosure.approve(payload) is not True:
            raise AccessDeniedError()
        if await disclosure.fresh(evidence) is not True:
            raise ScopeChangedError("Reranking evidence is stale.")
        scores = await provider.rank(payload)
        if type(scores) is not tuple or len(scores) != len(evidence):
            raise ValueError("Reranker must score all and only the submitted passages.")
        valid: dict[int, float] = {}
        for score in scores:
            if (
                type(score) is not Score
                or type(score.id) is not int
                or not 0 <= score.id < len(evidence)
                or score.id in valid
                or type(score.value) not in (int, float)
                or not math.isfinite(score.value)
            ):
                raise ValueError("Reranker returned malformed scores.")
            valid[score.id] = score.value
        ordered = sorted(valid, key=lambda identity: (-valid[identity], identity))
        output = tuple(replace(evidence[identity], score=valid[identity]) for identity in ordered)
        if await disclosure.fresh(evidence) is not True:
            raise ScopeChangedError("Reranking evidence is stale.")
        return RetrievalResult(output, result.trace_id)
