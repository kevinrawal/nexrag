"""Public NexRAG SDK for ingestion, retrieval and grounded generation."""

from nexrag.exceptions import NexRAGError
from nexrag.v1 import (
    AccessDeniedError,
    AsyncNexRAG,
    CapabilityError,
    CatalogError,
    Evidence,
    FileSource,
    IndexSnapshot,
    IndexUnavailable,
    NexRAG,
    OperationConflictError,
    ParseLimits,
    Region,
    RetrievalResult,
    RevisionConflictError,
    Scope,
    Settings,
    SQLiteIndexProfile,
    SQLiteVectorProfile,
    TextSource,
    VectorStoreError,
    WriteReceipt,
)

__version__ = "1.1.0"

__all__ = [
    "AccessDeniedError",
    "AsyncNexRAG",
    "CapabilityError",
    "CatalogError",
    "Evidence",
    "FileSource",
    "IndexSnapshot",
    "IndexUnavailable",
    "NexRAG",
    "NexRAGError",
    "OperationConflictError",
    "ParseLimits",
    "Region",
    "RetrievalResult",
    "RevisionConflictError",
    "Scope",
    "Settings",
    "TextSource",
    "SQLiteIndexProfile",
    "SQLiteVectorProfile",
    "VectorStoreError",
    "WriteReceipt",
    "__version__",
]
