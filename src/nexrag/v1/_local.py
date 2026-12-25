"""Ephemeral lexical retrieval for small, public, single-loop workloads."""

from __future__ import annotations

import re
from dataclasses import dataclass
from uuid import uuid4

from .contracts import (
    CapacityError,
    DocumentNotFoundError,
    EngineClosedError,
    Evidence,
    RetrievalResult,
    RevisionConflictError,
    WriteReceipt,
)

_MAX_DOCUMENTS = 1_000
_MAX_DOCUMENT_CHARS = 65_536
_MAX_TOTAL_CHARS = 1_048_576
_MAX_SOURCE_CHARS = 1_024
_MAX_QUERY_CHARS = 4_096
_WORD = re.compile(r"\w+")


def _require_text(value: str, name: str, limit: int) -> None:
    if isinstance(value, str) and len(value) > limit:
        message = f"{name} may contain at most {limit} characters."
        if name == "text":
            raise CapacityError(message)
        raise ValueError(message)
    if not isinstance(value, str) or not value or value.isspace():
        raise ValueError(f"{name} must be a nonblank string.")


def _terms(text: str) -> frozenset[str]:
    return frozenset(_WORD.findall(text.casefold()))


@dataclass(frozen=True, slots=True, repr=False)
class _Passage:
    revision: str
    source: str | None
    text: str
    terms: frozenset[str]


class LocalEngine:
    """Store one passage per document until close.

    Callers share one event loop. Operations never suspend between checking
    a revision and publishing its replacement. Source labels are descriptive,
    so ingesting the same label twice creates independent documents.
    """

    def __init__(self) -> None:
        self._documents: dict[str, _Passage] = {}
        self._total_chars = 0
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed:
            raise EngineClosedError("The local engine is closed.")

    def _current(self, document_id: str, expected_revision: str) -> _Passage:
        self._ensure_open()
        _require_text(document_id, "document_id", 128)
        _require_text(expected_revision, "expected_revision", 128)
        current = self._documents.get(document_id)
        if current is None:
            raise DocumentNotFoundError("Document not found.")
        if current.revision != expected_revision:
            raise RevisionConflictError("The document has changed since the supplied revision.")
        return current

    def _write(
        self, document_id: str, text: str, source: str | None, previous_chars: int
    ) -> WriteReceipt:
        _require_text(text, "text", _MAX_DOCUMENT_CHARS)
        total = self._total_chars - previous_chars + len(text)
        if total > _MAX_TOTAL_CHARS:
            raise CapacityError(f"Local text storage is limited to {_MAX_TOTAL_CHARS} characters.")

        passage = _Passage(uuid4().hex, source, text, _terms(text))
        receipt = WriteReceipt(
            document_id=document_id, active_revision=passage.revision, trace_id=uuid4().hex
        )
        self._documents[document_id] = passage
        self._total_chars = total
        return receipt

    async def ingest(self, text: str, *, source: str | None = None) -> WriteReceipt:
        self._ensure_open()
        if source is not None:
            _require_text(source, "source", _MAX_SOURCE_CHARS)
        if len(self._documents) >= _MAX_DOCUMENTS:
            raise CapacityError(f"Local storage is limited to {_MAX_DOCUMENTS} documents.")
        return self._write(uuid4().hex, text, source, 0)

    async def update(self, document_id: str, text: str, *, expected_revision: str) -> WriteReceipt:
        current = self._current(document_id, expected_revision)
        return self._write(document_id, text, current.source, len(current.text))

    async def delete(self, document_id: str, *, expected_revision: str) -> WriteReceipt:
        current = self._current(document_id, expected_revision)
        receipt = WriteReceipt(document_id=document_id, active_revision=None, trace_id=uuid4().hex)
        del self._documents[document_id]
        self._total_chars -= len(current.text)
        return receipt

    async def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        """Rank by fraction of distinct query terms matched, then original insertion order."""
        self._ensure_open()
        _require_text(query, "query", _MAX_QUERY_CHARS)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 100:
            raise ValueError("top_k must be an integer between 1 and 100.")

        terms = _terms(query)
        matches: list[Evidence] = []
        for document_id, passage in self._documents.items():
            overlap = len(terms & passage.terms)
            if overlap:
                matches.append(
                    Evidence(
                        document_id=document_id,
                        revision=passage.revision,
                        source=passage.source,
                        text=passage.text,
                        position=0,
                        score=overlap / len(terms),
                    )
                )
        matches.sort(key=lambda item: item.score, reverse=True)
        return RetrievalResult(evidence=tuple(matches[:top_k]), trace_id=uuid4().hex)

    async def aclose(self) -> None:
        self._closed = True
        self._documents.clear()
        self._total_chars = 0
