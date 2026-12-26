"""Grounded generation through the public SDK."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from pathlib import Path

from nexrag.v1 import AccessDeniedError, Action, AsyncNexRAG, Grant, NexRAG, Scope
from nexrag.v1.generation import ContentPolicy, ContextBudget, Delta, ExtractiveGenerator, Prompt


class CountingProvider:
    def __init__(self, citation: int = 1) -> None:
        self.calls = 0
        self.closed = False
        self.citation = citation

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Delta, None]:
        self.calls += 1
        try:
            yield Delta("Paris", (self.citation,))
            yield Delta(" trains", (self.citation,))
        finally:
            self.closed = True


def test_answer_has_provenance_and_skips_empty_retrieval() -> None:
    provider = CountingProvider()
    with NexRAG() as client:
        empty = client.answer("Paris", provider)
        assert empty.status == "insufficient_evidence"
        assert provider.calls == 0
        doc = client.ingest("Paris trains", source="rail")
        result = client.answer("Paris", ExtractiveGenerator())
        assert result.status == "ok"
        assert result.citations[0].evidence.document_id == doc.document_id
        assert result.text == "Paris trains"
        assert (
            client.answer("Paris", provider, budget=ContextBudget(20, 10)).status
            == "budget_exceeded"
        )
        assert provider.calls == 0


def test_invalid_citation_abstains(tmp_path: Path) -> None:
    provider = CountingProvider(9)
    with NexRAG(database=tmp_path / "guide.db") as client:
        client.ingest("Paris trains", operation_key="create")
        answer = client.answer("Paris", provider)
        assert answer.status == "invalid_citation"
        assert not answer.text and not answer.citations
    assert provider.calls == 1 and provider.closed


def test_paused_protected_stream_rejects_queued_output_after_revocation(tmp_path: Path) -> None:
    class Policy:
        revoked = False

        def authorize(self, scope: Scope, action: Action) -> Grant:
            if self.revoked:
                raise AccessDeniedError()
            return Grant("initial")

    async def allow(value: object) -> bool:
        return True

    async def run() -> None:
        policy, provider = Policy(), CountingProvider()
        async with AsyncNexRAG(
            database=tmp_path / "guide.db", scope=Scope("rail", "guide", "reader"), policy=policy
        ) as engine:
            await engine.ingest("Paris trains", operation_key="create")
            blocked = await engine.answer("Paris", provider)
            assert blocked.status == "blocked" and provider.calls == 0
            async with aclosing(
                engine.stream_answer(
                    "Paris", provider, policy=ContentPolicy(allow, allow, buffered=False)
                )
            ) as stream:
                assert (await anext(stream)).kind == "start"
                first = await anext(stream)
                assert first.delta is not None and first.delta.text == "Paris"
                await asyncio.sleep(0)
                policy.revoked = True
                last = await anext(stream)
                assert last.answer is not None and last.answer.status == "blocked"
                assert last.answer.partial and not last.answer.text
            assert provider.calls == 1 and provider.closed

    asyncio.run(run())
