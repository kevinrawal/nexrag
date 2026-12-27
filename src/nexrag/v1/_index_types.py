"""Identity and predicates shared by the SQLite catalog and its optional dense index."""

from dataclasses import dataclass

from ._vector_reuse import CatalogVersion, SQLiteVectorProfile
from .contracts import CatalogError


class IndexUnavailable(CatalogError):
    """The current catalog snapshot has no usable dense generation."""


@dataclass(frozen=True, slots=True)
class SQLiteIndexProfile:
    encoder_id: str
    revision: str
    dimensions: int

    def __post_init__(self) -> None:
        SQLiteVectorProfile(self.encoder_id, self.revision, self.dimensions)


@dataclass(frozen=True, slots=True)
class Region:
    value: int

    def __post_init__(self) -> None:
        if type(self.value) is not int or not 0 <= self.value < 2**63:
            raise ValueError("Region equality requires a nonnegative SQLite integer.")


@dataclass(frozen=True, slots=True)
class IndexSnapshot:
    version: CatalogVersion
    generation: str
    count: int
    profile: SQLiteIndexProfile


REGION_SCHEMA = """CREATE TABLE IF NOT EXISTS index_regions (
    document_id TEXT PRIMARY KEY, region INTEGER NOT NULL
)"""
