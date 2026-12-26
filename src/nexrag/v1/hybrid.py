"""Bounded exact ranking over host-supplied, authoritative memberships."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal, Protocol
from uuid import uuid4

from ._local import _MAX_QUERY_CHARS, _require_text, _terms
from .contracts import CapacityError, Evidence, RetrievalResult
from .state import ScopeChangedError

type Strategy = Literal["lexical", "dense", "hybrid"]
type Identity = tuple[str, str, int]
# The host returns approved text for this encoder or refuses the operation.
# Evidence is absent when the input is the search query.
type EmbeddingPolicy = Callable[[str, Evidence | None], str]


class Encoder(Protocol):
    """Stable encoder for public text and queries."""

    @property
    def revision(self) -> str: ...

    def encode(self, text: str) -> tuple[float, ...]: ...


@dataclass(frozen=True, slots=True)
class Candidate:
    evidence: Evidence
    vector: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Live evidence from the trusted host and its scope/publication version."""

    version: str
    candidates: tuple[Candidate, ...]
    encoder: str | None = None


@dataclass(frozen=True, slots=True)
class RankedResult:
    result: RetrievalResult
    branch_ranks: tuple[tuple[int | None, int | None], ...]
    requested: int

    @property
    def underfilled(self) -> bool:
        return len(self.branch_ranks) < self.requested


def _unit(vector: tuple[float, ...]) -> tuple[float, ...]:
    if not 1 <= len(vector) <= 4096:
        raise ValueError("Vectors need 1 to 4096 dimensions.")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in vector):
        raise ValueError("Vector components must be finite numbers.")
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("A vector needs a finite nonzero norm.")
    return tuple(value / norm for value in vector)


def _ranks(rows: dict[Identity, float]) -> dict[Identity, int]:
    ordered = sorted(rows, key=lambda identity: (-rows[identity], identity))
    return {identity: rank for rank, identity in enumerate(ordered, 1)}


def rank_snapshot(
    snapshot: Snapshot,
    query: str,
    *,
    current_version: Callable[[], str],
    strategy: Strategy = "lexical",
    query_vector: tuple[float, ...] | None = None,
    encoder: str | None = None,
    document_ids: frozenset[str] | None = None,
    source: str | None = None,
    top_k: int = 5,
    rrf_k: int = 60,
) -> RankedResult:
    """Apply the same predicates before ranking each branch and recheck freshness."""
    _require_text(query, "query", _MAX_QUERY_CHARS)
    if strategy not in ("lexical", "dense", "hybrid"):
        raise ValueError("Choose a known ranking strategy.")
    if type(top_k) is not int or not 1 <= top_k <= 100:
        raise ValueError("top_k must be between 1 and 100.")
    if type(rrf_k) is not int or not 1 <= rrf_k <= 1000:
        raise ValueError("rrf_k must be between 1 and 1000.")
    if len(snapshot.candidates) > 1000:
        raise CapacityError("Exact ranking accepts up to 1000 candidates.")
    if current_version() != snapshot.version:
        raise ScopeChangedError("Search snapshot changed.")

    terms = _terms(query)
    vector: tuple[float, ...] = ()
    if strategy != "lexical":
        if query_vector is None or not encoder or encoder != snapshot.encoder:
            raise ValueError("Dense ranking requires a query vector from the snapshot encoder.")
        vector = _unit(query_vector)

    lexical: dict[Identity, float] = {}
    dense: dict[Identity, float] = {}
    eligible: dict[Identity, Evidence] = {}
    total_chars = 0
    for candidate in snapshot.candidates:
        item = candidate.evidence
        if document_ids is not None and item.document_id not in document_ids:
            continue
        if source is not None and item.source != source:
            continue
        identity = (item.document_id, item.revision, item.position)
        if identity in eligible:
            raise ValueError("Candidate identities must be unique.")
        eligible[identity] = item
        total_chars += len(item.text)
        if total_chars > 1_048_576:
            raise CapacityError("Exact ranking accepts up to 1,048,576 code points.")
        if strategy != "dense" and (overlap := len(terms & _terms(item.text))):
            lexical[identity] = overlap / len(terms)
        if vector:
            if candidate.vector is None or len(candidate.vector) != len(vector):
                raise ValueError("Each eligible passage needs a matching vector.")
            dense[identity] = math.fsum(
                a * b for a, b in zip(vector, _unit(candidate.vector), strict=True)
            )

    left, right = _ranks(lexical), _ranks(dense)
    if strategy == "hybrid":
        scores = {
            identity: sum(
                1 / (rrf_k + branch[identity]) for branch in (left, right) if identity in branch
            )
            for identity in left.keys() | right.keys()
        }
    else:
        scores = lexical if strategy == "lexical" else dense
    selected = sorted(scores, key=lambda identity: (-scores[identity], identity))[:top_k]
    evidence = tuple(replace(eligible[key], score=scores[key]) for key in selected)
    ranks = tuple((left.get(key), right.get(key)) for key in selected)
    if current_version() != snapshot.version:
        raise ScopeChangedError("Search snapshot changed.")
    return RankedResult(RetrievalResult(evidence, uuid4().hex), ranks, top_k)
