"""Read-only search over host-owned public data. Never retain results across requests."""

from __future__ import annotations

import asyncio
import inspect
import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Never, Protocol
from uuid import uuid4

from nexrag.exceptions import NexRAGError

from ._clients import _worker
from .contracts import CapabilityError, CapacityError, Evidence, RetrievalResult


class ExternalSearchError(NexRAGError):
    """The service failed or returned unverifiable evidence."""


class PublicSearch(Protocol):
    """A borrowed, synchronous service returning current public passages in rank order."""

    def search(self, query: str, *, top_k: int) -> tuple[Evidence, ...]: ...


def _text(value: str, limit: int) -> None:
    if type(value) is not str or not 0 < len(value) <= limit or not value.strip() or "\0" in value:
        raise ValueError("Expected bounded, nonblank text.")
    value.encode("utf-8")


def _request(query: str, top_k: int) -> None:
    _text(query, 4096)
    if type(top_k) is not int or not 1 <= top_k <= 100:
        raise ValueError("Use an integer limit from 1 through 100.")


def _validated(rows: tuple[Evidence, ...], limit: int) -> tuple[Evidence, ...]:
    if inspect.iscoroutine(rows):
        rows.close()
    if type(rows) is not tuple or len(rows) > limit:
        raise ValueError
    documents: dict[str, tuple[str, str]] = {}
    seen: set[tuple[str, int]] = set()
    result = []
    for row in rows:
        if type(row) is not Evidence or row.source is None:
            raise ValueError
        _text(row.document_id, 128)
        _text(row.revision, 128)
        _text(row.source, 1024)
        _text(row.text, 65_536)
        version = (row.revision, row.source)
        if documents.setdefault(row.document_id, version) != version:
            raise ValueError
        if type(row.score) not in (int, float) or not math.isfinite(row.score):
            raise ValueError
        if type(row.position) is not int or row.position < 0:
            raise ValueError
        if row.page is not None and (type(row.page) is not int or row.page < 1):
            raise ValueError
        if row.start is not None or row.end is not None:
            if (
                type(row.start) is not int
                or type(row.end) is not int
                or row.start < 0
                or row.end - row.start != len(row.text)
            ):
                raise ValueError
        identity = (row.document_id, row.position)
        if identity in seen:
            raise ValueError
        seen.add(identity)
        result.append(replace(row))
    return tuple(result)


class ExternalSearch:
    """Public-only facade. The host owns, configures and closes the service."""

    def __init__(
        self,
        adapter: PublicSearch,
        *,
        access: Literal["public"],
        cache: object | None = None,
        max_concurrency: int = 1,
    ) -> None:
        if type(access) is not str or access != "public" or cache is not None:
            raise CapabilityError("External search requires public access and disabled reuse.")
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError("Provide a positive concurrency bound.")
        self._adapter = adapter
        self._slots = threading.BoundedSemaphore(max_concurrency)

    def _run(self, query: str, top_k: int) -> RetrievalResult:
        try:
            rows = self._adapter.search(query, top_k=top_k)
            return RetrievalResult(_validated(rows, top_k), uuid4().hex)
        except Exception:
            raise ExternalSearchError(
                "Cannot verify external search results.", stage="retrieve"
            ) from None

    def _admit(self, query: str, top_k: int) -> None:
        _request(query, top_k)
        if not self._slots.acquire(blocking=False):
            raise CapacityError("External search capacity exhausted.")

    def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        """Execute a blocking request outside application event loops."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("Use aretrieve inside a running event loop.")
        self._admit(query, top_k)
        try:
            return self._run(query, top_k)
        finally:
            self._slots.release()

    async def aretrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        """Cancellation drains the borrowed blocking call before releasing its permit."""
        self._admit(query, top_k)
        try:
            return await _worker(self._run, query, top_k)
        finally:
            self._slots.release()

    def ingest(self, *args: object, **kwargs: object) -> Never:
        raise CapabilityError("External services own all mutations and write receipts.")

    ingest_source = ingest_batch = update = delete = receipt = ingest


def _vector(values: Sequence[float], dimensions: int) -> list[float]:
    if inspect.iscoroutine(values):
        values.close()
        raise ValueError
    if len(values) != dimensions:
        raise ValueError
    values = tuple(values)
    if len(values) != dimensions:
        raise ValueError
    if any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 3.4e38 for v in values):
        raise ValueError
    norm = math.hypot(*values)
    if not 1e-15 <= norm <= 1e15:
        raise ValueError
    return [float(v) for v in values]


@dataclass(frozen=True, slots=True)
class QdrantSearch:
    """Borrow a Qdrant client with one current, public, unnamed cosine index."""

    client: Any = field(repr=False)
    collection: str = field(repr=False)
    encode: Callable[[str], Sequence[float]] = field(repr=False)
    dimensions: int
    encoder_revision: str

    def __post_init__(self) -> None:
        _text(self.collection, 255)
        _text(self.encoder_revision, 128)
        if type(self.dimensions) is not int or not 1 <= self.dimensions <= 65536:
            raise ValueError("Use 1 to 65536 dimensions.")

    def _ready(self) -> None:
        info = self.client.get_collection(collection_name=self.collection)
        schema = info.config.params.vectors
        metadata = info.config.metadata
        if (
            info.status != "green"
            or schema.distance != "Cosine"
            or schema.size != self.dimensions
            or schema.multivector_config is not None
            or metadata["encoder_revision"] != self.encoder_revision
            or metadata["access"] != "public"
        ):
            raise ValueError

    def _search(self, query: str, top_k: int) -> tuple[Evidence, ...]:
        self._ready()
        vector = _vector(self.encode(query), self.dimensions)
        response = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=top_k,
            with_payload=True,
            with_vectors=True,
        )
        if getattr(response, "error", None) or len(response.points) > top_k:
            raise ValueError
        ids = [p.id for p in response.points]
        if any(type(item) not in (str, int) or not str(item).strip() for item in ids):
            raise ValueError
        if len(set(ids)) != len(ids):
            raise ValueError
        fresh = (
            self.client.retrieve(
                collection_name=self.collection,
                ids=ids,
                with_payload=True,
                with_vectors=True,
            )
            if ids
            else []
        )
        latest = {r.id: r for r in fresh}
        if len(fresh) != len(ids) or set(latest) != set(ids):
            raise ValueError
        hits = []
        for point in response.points:
            record = latest[point.id]
            item = point.payload
            if (
                item != record.payload
                or point.vector != record.vector
                or item["membership_id"] != str(point.id)
                or item["encoder_revision"] != self.encoder_revision
            ):
                raise ValueError
            _vector(point.vector, self.dimensions)
            hits.append(
                Evidence(
                    document_id=item["document_id"],
                    revision=item["revision"],
                    source=item["source"],
                    text=item["text"],
                    position=item["position"],
                    score=point.score,
                    page=item.get("page"),
                    start=item.get("start"),
                    end=item.get("end"),
                )
            )
        self._ready()
        return _validated(tuple(hits), top_k)

    def search(self, query: str, *, top_k: int) -> tuple[Evidence, ...]:
        """Recheck collection readiness and exact returned memberships on every query."""
        _request(query, top_k)
        try:
            return self._search(query, top_k)
        except Exception:
            raise ExternalSearchError(
                "Check the Qdrant collection, memberships and encoder."
            ) from None
