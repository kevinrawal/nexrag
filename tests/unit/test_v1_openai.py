"""Exercise the real client serialization with a local mocked HTTP transport."""

import asyncio
import json

import pytest

from nexrag.v1 import AsyncNexRAG
from nexrag.v1.openai import OpenAIChatGenerator


@pytest.mark.parametrize(("citations", "expected"), [([1], "ok"), ([9], "failed")])
def test_openai_structured_adapter(citations: list[int], expected: str) -> None:
    httpx = pytest.importorskip("httpx")
    sdk = pytest.importorskip("openai")
    seen = []

    def respond(request):
        sent = json.loads(request.content)
        seen.append(sent)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": "structured-test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {"claims": [{"text": "Paris trains", "citations": citations}]}
                            ),
                        },
                    }
                ],
            },
        )

    async def run() -> None:
        async with (
            sdk.AsyncOpenAI(
                api_key="unused-local-fixture",
                base_url="https://fixture.invalid/v1",
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
            ) as transport,
            AsyncNexRAG() as engine,
        ):
            await engine.ingest("Paris trains", source="internal source")
            answer = await engine.answer("Paris", OpenAIChatGenerator(transport, "structured-test"))
            assert answer.status == expected
            if expected == "ok":
                assert answer.citations[0].evidence.source == "internal source"

    asyncio.run(run())
    assert len(seen) == 1
    assert seen[0]["max_completion_tokens"] == 512
    assert seen[0]["response_format"]["json_schema"]["strict"] is True
    assert [m["role"] for m in seen[0]["messages"]] == ["system", "user"]
    assert "internal source" not in seen[0]["messages"][1]["content"]
