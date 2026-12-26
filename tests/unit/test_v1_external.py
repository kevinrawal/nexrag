"""Read-only host contracts and optional real Qdrant local-mode conformance."""

import asyncio
import os
import re
import threading
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest

from nexrag.v1.contracts import CapabilityError, CapacityError, Evidence
from nexrag.v1.external import ExternalSearch, ExternalSearchError, QdrantSearch

_HIT = Evidence("guide", "r1", "public guide", "Paris", 0, 0.95)


class Service:
    def __init__(self, *rows: Evidence):
        self.rows = rows
        self.calls = 0

    def search(self, query: str, *, top_k: int) -> tuple[Evidence, ...]:
        self.calls += 1
        return self.rows


def test_public_read_only_revalidates_without_reuse() -> None:
    service = Service(_HIT, replace(_HIT, position=1))
    with pytest.raises(CapabilityError):
        ExternalSearch(service, access="protected")
    with pytest.raises(CapabilityError):
        ExternalSearch(service, access="public", cache=object())
    reader = ExternalSearch(service, access="public")
    for method in (
        reader.ingest,
        reader.ingest_source,
        reader.ingest_batch,
        reader.update,
        reader.delete,
        reader.receipt,
    ):
        with pytest.raises(CapabilityError):
            method("value")
    assert not service.calls
    first = reader.retrieve("city")
    assert [e.position for e in first.evidence] == [0, 1]
    assert first.evidence[0] is not _HIT
    service.rows = (replace(_HIT, revision="r2", text="Berlin"),)
    second = reader.retrieve("city")
    assert second.trace_id != first.trace_id
    assert second.evidence[0].text == "Berlin"
    service.rows = ()
    assert reader.retrieve("city").status == "insufficient_evidence"
    assert service.calls == 3


@pytest.mark.parametrize(
    "invalid",
    [
        {"document_id": ""},
        {"revision": " "},
        {"source": None},
        {"score": float("nan")},
        {"score": True},
        {"page": 0},
        {"position": -1},
        {"start": 0, "end": 10},
        {"start": None, "end": 5},
        {"text": "\0"},
        {"page": False},
    ],
)
def test_bad_payload_rejects_entire_response(invalid: dict[str, object]) -> None:
    service = Service(_HIT, replace(_HIT, **({"position": 1} | invalid)))
    with pytest.raises(ExternalSearchError):
        ExternalSearch(service, access="public").retrieve("city")


def test_identity_and_input_limits() -> None:
    service = Service(_HIT, _HIT)
    reader = ExternalSearch(service, access="public")
    with pytest.raises(ExternalSearchError):
        reader.retrieve("city")
    service.rows = (_HIT, replace(_HIT, revision="r2", position=1))
    with pytest.raises(ExternalSearchError):
        reader.retrieve("city")
    with pytest.raises(ExternalSearchError):
        reader.retrieve("city", top_k=1)
    with pytest.raises(ValueError):
        reader.retrieve("city", top_k=True)
    with pytest.raises(ValueError):
        reader.retrieve(" ")
    with pytest.raises(ValueError):
        ExternalSearch(service, access="public", max_concurrency=False)


def test_provider_errors_are_sanitized() -> None:
    class Failed:
        def search(self, query: str, *, top_k: int) -> tuple[Evidence, ...]:
            raise RuntimeError("private credential")

    with pytest.raises(ExternalSearchError) as caught:
        ExternalSearch(Failed(), access="public").retrieve("private query")
    assert "private" not in str(caught.value)
    assert caught.value.__suppress_context__


def test_async_cancellation_drains_borrowed_service() -> None:
    entered, release = threading.Event(), threading.Event()

    class Blocked:
        def search(self, query: str, *, top_k: int) -> tuple[Evidence, ...]:
            entered.set()
            assert release.wait(5)
            return (_HIT,)

    async def run() -> None:
        reader = ExternalSearch(Blocked(), access="public")
        with pytest.raises(RuntimeError):
            reader.retrieve("city")
        task = asyncio.create_task(reader.aretrieve("city"))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            task.cancel()
            await asyncio.sleep(0)
            with pytest.raises(CapacityError):
                await reader.aretrieve("city")
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (await reader.aretrieve("city")).evidence == (_HIT,)

    asyncio.run(run())


@pytest.fixture(params=["local", "http"])
def client(request: pytest.FixtureRequest) -> Iterator[Any]:
    qdrant = pytest.importorskip("qdrant_client")
    models = qdrant.models
    if request.param == "http":
        url = os.getenv("NEXRAG_TEST_QDRANT_URL")
        if not url:
            pytest.skip("Start the disposable Qdrant server to test HTTP transport.")
        if re.fullmatch(r"http://127\.0\.0\.1:[0-9]+", url) is None:
            pytest.fail("Use a loopback HTTP URL for the disposable server.")
        host = qdrant.QdrantClient(url=url)
    else:
        host = qdrant.QdrantClient(":memory:")
    created = False
    try:
        host.create_collection(
            "guide",
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
            metadata={"access": "public", "encoder_revision": "v1"},
        )
        created = True
        host.upsert(
            "guide",
            points=[
                models.PointStruct(
                    id=ordinal,
                    vector=vec,
                    payload={
                        "membership_id": str(ordinal),
                        "document_id": "guide",
                        "position": ordinal,
                        "revision": "r1",
                        "encoder_revision": "v1",
                        "source": "book",
                        "text": body,
                        "page": ordinal + 1,
                        "start": 0,
                        "end": len(body),
                    },
                )
                for ordinal, (body, vec) in enumerate(
                    [("Paris", [1.0, 0.0]), ("Berlin", [0.0, 1.0])]
                )
            ],
        )
        yield host
    finally:
        try:
            if created:
                host.delete_collection("guide")
        finally:
            host.close()


def test_qdrant_reads_current_rows(client: Any) -> None:
    adapter = QdrantSearch(client, "guide", lambda query: [1.0, 0.0], 2, "v1")
    reader = ExternalSearch(adapter, access="public")
    first = reader.retrieve("city", top_k=1)
    assert first.evidence == (Evidence("guide", "r1", "book", "Paris", 0, 1.0, 1, 0, 5),)
    assert asyncio.run(reader.aretrieve("city")).evidence[1].text == "Berlin"
    client.delete("guide", points_selector=[0], wait=True)
    assert reader.retrieve("city").evidence[0].text == "Berlin"
    client.delete("guide", points_selector=[1], wait=True)
    assert reader.retrieve("city").status == "insufficient_evidence"
    assert client.count("guide").count == 0


def test_qdrant_checks_schema_before_encoding(client: Any) -> None:
    calls = []

    def encode(query: str) -> list[float]:
        calls.append(query)
        return [1.0, 0.0]

    adapter = QdrantSearch(client, "guide", encode, 2, "v1")
    for invalid in [replace(adapter, dimensions=3), replace(adapter, encoder_revision="v2")]:
        with pytest.raises(ExternalSearchError):
            invalid.search("city", top_k=1)
    assert not calls
    for vector in ([1.0], [0.0, 0.0], [float("nan"), 0.0], [True, False]):
        with pytest.raises(ExternalSearchError):
            replace(adapter, encode=lambda q, value=vector: value).search("city", top_k=1)
    with pytest.raises(ValueError):
        replace(adapter, dimensions=0)


def test_qdrant_rechecks_membership_and_rejects_missing_rows(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = ExternalSearch(
        QdrantSearch(client, "guide", lambda q: [1.0, 0.0], 2, "v1"), access="public"
    )
    client.set_payload("guide", payload={"membership_id": "wrong"}, points=[0])
    with pytest.raises(ExternalSearchError):
        reader.retrieve("city")
    client.set_payload("guide", payload={"membership_id": "0"}, points=[0])
    original = client.query_points

    def interrupted(**kwargs: object) -> object:
        results = original(**kwargs)
        client.delete("guide", points_selector=[0], wait=True)
        return results

    monkeypatch.setattr(client, "query_points", interrupted)
    with pytest.raises(ExternalSearchError):
        reader.retrieve("city")


@pytest.mark.parametrize("condition", ["repeated", "failed", "changed"])
def test_qdrant_rejects_unverified_membership(
    client: Any, monkeypatch: pytest.MonkeyPatch, condition: str
) -> None:
    reader = ExternalSearch(
        QdrantSearch(client, "guide", lambda q: [1.0, 0.0], 2, "v1"),
        access="public",
    )
    original = client.query_points

    def interfere(**kwargs: object) -> object:
        result = original(**kwargs)
        if condition == "repeated":
            result.points[1] = result.points[0]
        elif condition == "failed":
            result.error = "partial"
        else:
            client.set_payload("guide", payload={"revision": "r2"}, points=[0])
        return result

    monkeypatch.setattr(client, "query_points", interfere)
    with pytest.raises(ExternalSearchError):
        reader.retrieve("city")
