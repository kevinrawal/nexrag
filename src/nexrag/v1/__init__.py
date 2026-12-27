"""Preview of the v1 local SDK. Existing applications can keep importing nexrag."""

from nexrag.exceptions import NexRAGError
from nexrag.v1._clients import AsyncNexRAG, NexRAG
from nexrag.v1._index_types import IndexSnapshot, IndexUnavailable, Region, SQLiteIndexProfile
from nexrag.v1._vector_reuse import SQLiteVectorProfile, VectorStoreError
from nexrag.v1.contracts import (
    CapabilityError,
    CapacityError,
    CatalogError,
    DocumentNotFoundError,
    EngineClosedError,
    Evidence,
    OperationConflictError,
    RetrievalResult,
    RevisionConflictError,
    SourceOutcome,
    WriteReceipt,
)

from .access import AccessDeniedError, Action, Grant, Policy, Scope
from .config import ManagedSecretRef, SecretBackend, SecretRef, Settings
from .sources import (
    Chunk,
    DoclingParser,
    FileSource,
    Page,
    ParseError,
    ParseLimits,
    Parser,
    TextSource,
    parse_source,
)
from .state import EvidenceCache, ScopeChangedError, Session, SessionStore, Turn

__all__ = [
    "EvidenceCache",
    "Session",
    "SessionStore",
    "Turn",
    "ScopeChangedError",
    "AccessDeniedError",
    "Action",
    "Grant",
    "Policy",
    "Scope",
    "FileSource",
    "TextSource",
    "Page",
    "Chunk",
    "Parser",
    "ParseLimits",
    "ParseError",
    "DoclingParser",
    "parse_source",
    "SourceOutcome",
    "Settings",
    "SecretRef",
    "ManagedSecretRef",
    "SecretBackend",
    "AsyncNexRAG",
    "CapabilityError",
    "CapacityError",
    "CatalogError",
    "DocumentNotFoundError",
    "EngineClosedError",
    "Evidence",
    "IndexSnapshot",
    "IndexUnavailable",
    "NexRAG",
    "NexRAGError",
    "OperationConflictError",
    "Region",
    "RetrievalResult",
    "RevisionConflictError",
    "SQLiteIndexProfile",
    "SQLiteVectorProfile",
    "VectorStoreError",
    "WriteReceipt",
]
