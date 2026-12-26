"""Revalidate permissions and send only the approved reranker payload."""

import asyncio
from dataclasses import asdict

import pytest

from nexrag.v1 import AccessDeniedError, Evidence, RetrievalResult, ScopeChangedError
from nexrag.v1.rerank import Disclosure, Payload, Score, rerank


EVIDENCE = (
    Evidence("internal-A", "rev-A", "private label", "Paris [SECRET]", 0, 0.8),
    Evidence("internal-B", "rev-B", "another label", "Berlin trains", 0, 0.5),
)


class Provider:
    def __init__(self) -> None:
        self.received = []

    async def rank(self, payload: Payload) -> tuple[Score, ...]:
        self.received.append(asdict(payload))
        return (Score(1, 2.0), Score(0, 1.0))


async def allow(value: object) -> bool:
    return True


def test_reranker_sees_sanitized_text_and_preserves_provenance() -> None:
    provider = Provider()
    gate = Disclosure(lambda value: value.replace("[SECRET]", "[redacted]"), allow, allow)
    original = RetrievalResult(EVIDENCE, "trace")
    result = asyncio.run(rerank("Paris", original, provider, disclosure=gate))
    assert provider.received == [
        {
            "question": "Paris",
            "passages": ({"id": 0, "text": "Paris [redacted]"}, {"id": 1, "text": "Berlin trains"}),
        }
    ]
    assert [hit.document_id for hit in result.evidence] == ["internal-B", "internal-A"]
    assert result.evidence[1].text == "Paris [SECRET]"
    assert result.trace_id == original.trace_id


def test_refused_and_stale_results_fail_closed() -> None:
    async def refuse(value: object) -> bool:
        return False

    async def run() -> None:
        provider = Provider()
        original = RetrievalResult(EVIDENCE, "trace")
        with pytest.raises(AccessDeniedError):
            await rerank("Paris", original, provider, disclosure=Disclosure(str, refuse, allow))
        assert provider.received == []
        versions = iter([True, True, False])

        async def current(value: object) -> bool:
            return next(versions)

        with pytest.raises(ScopeChangedError):
            await rerank("Paris", original, provider, disclosure=Disclosure(str, allow, current))
        assert len(provider.received) == 1

    asyncio.run(run())
