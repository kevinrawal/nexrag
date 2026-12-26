"""Private contract for opt-in reuse of public SQLite passage vectors."""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from .contracts import CatalogError, Evidence
from .hybrid import _unit

type Vector = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class SQLiteVectorProfile:
    """Explicit reuse identity and capacity for a managed public catalog."""

    encoder_id: str
    revision: str
    dimensions: int
    input_transform_id: str = "identity-v1"
    max_entries: int = 10_000

    def __post_init__(self) -> None:
        for value in (self.encoder_id, self.revision, self.input_transform_id):
            if type(value) is not str or not value.strip() or len(value) > 256:
                raise ValueError(
                    "Vector profile identities must be nonblank strings up to 256 characters."
                )
        if type(self.dimensions) is not int or not 1 <= self.dimensions <= 4096:
            raise ValueError("Vector profiles need 1 to 4096 dimensions.")
        if type(self.max_entries) is not int or not 1 <= self.max_entries <= 10_000:
            raise ValueError("Vector profile capacity must be between 1 and 10000 entries.")


@dataclass(frozen=True, slots=True)
class CatalogVersion:
    incarnation: str
    epoch: int


@dataclass(frozen=True, slots=True)
class VectorKey:
    catalog_id: str
    document_id: str
    revision: str
    position: int
    encoder_id: str
    encoder_revision: str
    dimensions: int
    input_transform_id: str
    approved_input_digest: bytes

    @classmethod
    def from_passage(
        cls, catalog_id: str, item: Evidence, profile: SQLiteVectorProfile, approved_text: str
    ) -> "VectorKey":
        return cls(
            catalog_id,
            item.document_id,
            item.revision,
            item.position,
            profile.encoder_id,
            profile.revision,
            profile.dimensions,
            profile.input_transform_id,
            hashlib.sha256(approved_text.encode("utf-8")).digest(),
        )


class VectorStoreError(CatalogError):
    """An opted-in vector store could not perform its operation."""


def validate_vector(vector: Vector, dimensions: int) -> None:
    """Validate the stored shape and the same numeric rules used by exact ranking."""
    if type(vector) is not tuple or not 1 <= dimensions <= 4096 or len(vector) != dimensions:
        raise ValueError("Vector dimensions do not match the configured profile.")
    try:
        _unit(vector)
    except OverflowError as exc:
        raise ValueError("Vector components must be finite numbers.") from exc


class VectorStore(Protocol):
    """Each operation owns and closes its transaction before returning."""

    def lookup(
        self, version: CatalogVersion, keys: tuple[VectorKey, ...]
    ) -> Mapping[VectorKey, Vector]:
        """Read only requested keys from the expected version. Omit misses."""

    def publish(
        self, version: CatalogVersion, entries: Mapping[VectorKey, Vector], *, max_entries: int
    ) -> None:
        """Validate and publish all entries, evict stale rows and enforce capacity atomically."""

    def purge(self, catalog_id: str) -> int:
        """Evict all stored vectors for this catalog and return the number removed."""
