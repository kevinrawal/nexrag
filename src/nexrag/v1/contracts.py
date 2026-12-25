"""Immutable public values for the offline retrieval preview."""

from dataclasses import dataclass, field
from typing import Literal

from nexrag.exceptions import NexRAGError


class EngineClosedError(NexRAGError):
    """The engine no longer accepts operations."""


class CapabilityError(NexRAGError):
    """The requested operation is unavailable in this profile."""


class DocumentNotFoundError(NexRAGError):
    """No live document matches the supplied identifier."""


class RevisionConflictError(NexRAGError):
    """The document has changed since the caller last read it."""


class CatalogError(NexRAGError):
    """The local catalog could not complete or acknowledge an operation."""


class OperationConflictError(NexRAGError):
    """An operation key was already used for another request."""


class CapacityError(NexRAGError):
    """The operation would exceed the local engine's limits."""


@dataclass(frozen=True, slots=True)
class WriteReceipt:
    """A successful write. Deletion leaves no active revision."""

    document_id: str
    active_revision: str | None
    trace_id: str


@dataclass(frozen=True, slots=True)
class Evidence:
    """One matching passage with its original text and zero-based position."""

    document_id: str
    revision: str
    source: str | None = field(repr=False)
    text: str = field(repr=False)
    position: int
    score: float
    page: int | None = None
    start: int | None = None
    end: int | None = None


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """A snapshot of matching evidence, ordered by descending score."""

    evidence: tuple[Evidence, ...]
    trace_id: str

    @property
    def status(self) -> Literal["ok", "insufficient_evidence"]:
        return "ok" if self.evidence else "insufficient_evidence"


@dataclass(frozen=True, slots=True)
class SourceOutcome:
    """One bounded batch result. Keep the same key when retrying this input."""

    operation_key: str = field(repr=False)
    receipt: WriteReceipt | None
    error: str | None
