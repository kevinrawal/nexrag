# Search an existing public index

Use `ExternalSearch` when the application already owns a service that returns public, current passages. The application owns all ingestion, authorization of public content, index readiness, revision changes, cleanup and the lifecycle of the supplied clients.

## Local Qdrant walkthrough

Install the `qdrant` extra. Run this example from an environment with the SDK and `qdrant-client` 1.21.0. Everything stays in memory. The application loads one fixture and closes its client. NexRAG only reads.

```python
from qdrant_client import QdrantClient, models
from nexrag.v1.external import ExternalSearch, QdrantSearch

def encode(query: str) -> list[float]:
    # Two dimensions for this controlled example only.
    return [1.0, 0.0] if "rail" in query.lower() else [0.0, 1.0]

client = QdrantClient(":memory:")
try:
    client.create_collection(
        "guide",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        metadata={"access": "public", "encoder_revision": "example-1"},
    )
    client.upsert(
        "guide",
        points=[
            models.PointStruct(
                id=42,
                vector=encode("rail"),
                payload={
                    "membership_id": "42",
                    "document_id": "travel",
                    "revision": "edition-3",
                    "encoder_revision": "example-1",
                    "source": "rail-guide.txt",
                    "position": 0,
                    "text": "Rail passengers can bring one bicycle.",
                },
            )
        ],
    )
    adapter = QdrantSearch(
        client, collection="guide", encode=encode,
        dimensions=2, encoder_revision="example-1",
    )
    reader = ExternalSearch(adapter, access="public")
    hit, = reader.retrieve("rail", top_k=1).evidence
    print(hit.source, hit.revision, hit.text)
finally:
    client.close()
```

Expected output

```text
rail-guide.txt edition-3 Rail passengers can bring one bicycle.
```

The collection must have one unnamed cosine vector per point, current public data only and the same encoder revision on each point and the collection. Set `membership_id` to the string representation of the stable point ID. Keep identical passages in separate positions. The application must remove retired memberships before exposing a replacement. A migration that cannot satisfy this condition needs a separate collection and a host-controlled cutover.

On every request, the adapter checks collection health and metadata before invoking the encoder. It checks dimensions and finite numeric values, queries for the requested candidates, then reads back exactly their IDs. Changed vectors, missing points, inconsistent metadata and mismatched revisions fail the entire request. A final collection check precedes handoff. This adds read calls and transfers full vectors. The separate reads cannot prove a transactional snapshot, completeness or the absence of later changes.

## Bring an existing service

Supply a synchronous `search(query: str, *, top_k: int) -> tuple[Evidence, ...]` method to `ExternalSearch`. It must return at most the requested number of current passages in rank order. Each document must have one revision and source label across the result. Identify occurrences by document ID and zero-based position. Supply a finite score, nonblank text and optional one-based page and half-open Unicode offsets. Offsets must span the returned text exactly.

Use `reader.retrieve(...)` outside an event loop or `await reader.aretrieve(...)` inside one. The default limit is one active call per facade. Increase `max_concurrency` only for thread-safe host bindings. A saturated facade raises `CapacityError` immediately. Cancellation waits for the blocking call to drain before releasing capacity. The host must set transport deadlines and retries.

No evidence or answer cache is enabled. Each search receives a fresh trace ID. Protected access, managed writes, write receipts and reuse are refused. Use the managed profile for protected data. Malformed results and service failures raise `ExternalSearchError` without including raw provider diagnostics.

## Verification limits

Run `uv run --extra dev --extra qdrant pytest tests/unit/test_v1_external.py`. The fixture exercises local in-memory mode on Linux x86-64, Python 3.12.14 and qdrant-client 1.21.0. It includes a real deletion between search and readback, malformed membership IDs, a changed revision, an encoder mismatch and async use. The service contract tests cover cancellation, saturation and refusal of writes. Replicated reads, distributed readiness, protected Qdrant access and live embedding providers remain unqualified.

## Verify Qdrant over HTTP

Start a fresh Qdrant 1.18.1 container on loopback, run the fixture with the locked 1.18 client, then remove the container.

```sh
container=$(docker run --rm -d -p 127.0.0.1::6333 qdrant/qdrant:v1.18.1)
trap 'docker stop "$container" >/dev/null' EXIT
endpoint="http://$(docker port "$container" 6333/tcp)"
curl --fail --silent --retry 5 --retry-connrefused "$endpoint/readyz"
NEXRAG_TEST_QDRANT_URL="$endpoint" uv run --locked --extra dev --extra qdrant pytest tests/unit/test_v1_external.py
```

The HTTP fixture checks collection metadata and confirms current memberships after search. It exercises deletion between search and readback, changes in payload revision and mismatched encoder configuration. The fixture uses a disposable, single-node instance. A replicated cluster requires its own consistency and readiness qualification.
