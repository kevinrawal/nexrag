"""Preview of the v1 local SDK. Existing applications can keep importing nexrag."""

from nexrag.exceptions import NexRAGError
from nexrag.v1._clients import AsyncNexRAG, NexRAG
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
    WriteReceipt,
)

__all__ = [
    "AsyncNexRAG",
    "CapabilityError",
    "CapacityError",
    "CatalogError",
    "DocumentNotFoundError",
    "EngineClosedError",
    "Evidence",
    "NexRAG",
    "NexRAGError",
    "OperationConflictError",
    "RetrievalResult",
    "RevisionConflictError",
    "WriteReceipt",
]
