"""Run one cited model request and a small public embedding workload."""

import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from openai import AsyncOpenAI, OpenAI

from nexrag.v1 import AsyncNexRAG
from nexrag.v1.openai import OpenAIChatGenerator


class Encoder:
    def __init__(self, client: OpenAI, model: str) -> None:
        self.client = client
        self.revision = model

    def encode(self, text: str) -> tuple[float, ...]:
        return tuple(
            self.client.embeddings.create(model=self.revision, input=text).data[0].embedding
        )


async def verify(path: Path) -> None:
    async with (
        AsyncOpenAI(max_retries=0, timeout=20) as generator_client,
        AsyncNexRAG(database=path) as engine,
    ):
        document = await engine.ingest(
            "The Paris schedule says trains leave daily.",
            source="fixture",
            operation_key="fixture-a",
        )
        await engine.ingest(
            "The Oslo ferry operates every Monday.", source="fixture", operation_key="fixture-b"
        )
        with OpenAI(max_retries=0, timeout=20) as embedding_client:
            encoder = Encoder(embedding_client, os.environ["NEXRAG_EMBEDDING_MODEL"])
            result = await engine.search_exact(
                "Paris train schedule", strategy="hybrid", encoder=encoder, top_k=1
            )
        assert result.result.evidence[0].document_id == document.document_id
        answer = await engine.answer(
            "Where do trains leave daily?",
            OpenAIChatGenerator(generator_client, os.environ["NEXRAG_GENERATION_MODEL"]),
            top_k=1,
        )
        assert answer.status == "ok", answer.status
        assert "paris" in answer.text.lower()
        assert {item.evidence.document_id for item in answer.citations} == {document.document_id}
        print("Live structured answer and hybrid embedding checks passed.")


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Live qualification requires an authorized OPENAI_API_KEY.")
    with TemporaryDirectory() as directory:
        asyncio.run(verify(Path(directory) / "fixture.sqlite"))
