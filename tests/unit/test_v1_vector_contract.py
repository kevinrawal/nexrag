"""An in-memory test double for the private vector reuse contract."""

from collections.abc import Mapping
from dataclasses import replace

import pytest

from nexrag.v1 import Evidence, ScopeChangedError
from nexrag.v1._vector_reuse import (
    CatalogVersion,
    SQLiteVectorProfile,
    Vector,
    VectorKey,
    VectorStore,
    validate_vector,
)


class MemoryVectorStore:
    """Fixture that checks version, batches and capacity without SQLite."""

    def __init__(self, version: CatalogVersion) -> None:
        self.version = version
        self.entries: dict[VectorKey, Vector] = {}

    def lookup(
        self, version: CatalogVersion, keys: tuple[VectorKey, ...]
    ) -> Mapping[VectorKey, Vector]:
        self._check_version(version)
        return {key: self.entries[key] for key in keys if key in self.entries}

    def publish(
        self, version: CatalogVersion, entries: Mapping[VectorKey, Vector], *, max_entries: int
    ) -> None:
        self._check_version(version)
        for key, vector in entries.items():
            if key.catalog_id != version.incarnation:
                raise ValueError("Vector key belongs to a different catalog.")
            validate_vector(vector, key.dimensions)
        self.entries.update(entries)
        while len(self.entries) > max_entries:
            del self.entries[next(iter(self.entries))]

    def purge(self, catalog_id: str) -> int:
        removed = [key for key in self.entries if key.catalog_id == catalog_id]
        for key in removed:
            del self.entries[key]
        return len(removed)

    def _check_version(self, version: CatalogVersion) -> None:
        if version != self.version:
            raise ScopeChangedError("The public search snapshot changed.")


def test_store_distinguishes_misses_provenance_and_stale_publication() -> None:
    version = CatalogVersion("catalog", 1)
    profile = SQLiteVectorProfile("fixture", "v1", 2)
    passage = Evidence("document", "revision", None, "passage text", 0, 0.0)
    key = VectorKey.from_passage("catalog", passage, profile, passage.text)
    other_keys = (
        replace(key, catalog_id="replacement"),
        replace(key, document_id="another"),
        replace(key, revision="replacement"),
        replace(key, position=1),
        replace(key, encoder_id="other"),
        replace(key, encoder_revision="v2"),
        replace(key, dimensions=3),
        replace(key, input_transform_id="normalize-v2"),
        VectorKey.from_passage("catalog", passage, profile, "different approved text"),
    )
    store: VectorStore = MemoryVectorStore(version)
    assert store.lookup(version, (key,)) == {}
    store.publish(version, {key: (0.0, 1.0)}, max_entries=profile.max_entries)
    assert store.lookup(version, (key, *other_keys)) == {key: (0.0, 1.0)}
    with pytest.raises(ScopeChangedError):
        store.publish(replace(version, epoch=2), {key: (1.0, 0.0)}, max_entries=profile.max_entries)
    assert store.purge(version.incarnation) == 1
    assert store.lookup(version, (key,)) == {}


@pytest.mark.parametrize("vector", [(0.0, 0.0), (float("nan"), 1.0), (1.0,), (1.0, float("inf"))])
def test_store_rejects_entire_invalid_batch(vector: Vector) -> None:
    version = CatalogVersion("catalog", 1)
    profile = SQLiteVectorProfile("fixture", "v1", 2)
    passage = Evidence("document", "revision", None, "passage text", 0, 0.0)
    first = VectorKey.from_passage("catalog", passage, profile, passage.text)
    second = replace(first, position=1)

    store: VectorStore = MemoryVectorStore(version)
    with pytest.raises(ValueError):
        store.publish(version, {first: (0.0, 1.0), second: vector}, max_entries=10)
    assert store.lookup(version, (first, second)) == {}
