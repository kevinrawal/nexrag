# Generate an answer with citations

```python
from nexrag.v1 import NexRAG
from nexrag.v1.generation import ExtractiveGenerator

with NexRAG() as engine:
    engine.ingest("The Paris train leaves daily.", source="schedule")
    answer = engine.answer("When does the Paris train leave?", ExtractiveGenerator())
    assert answer.status == "ok"
    print(answer.text, answer.citations[0].evidence.source)
```

The built-in extractive provider makes the example reproducible offline. A custom generator receives the question and numbered passages in a structured prompt and yields text fragments with citation IDs. IDs map to the original evidence spans. Attribution verifies that the passage exists in the prompt. Evaluating whether a passage supports the text requires a separate check.

For async streaming, wrap `engine.stream_answer(...)` in `contextlib.aclosing` so a consumer that exits early closes the provider. For protected data supply a host-approved content policy and a policy grant for generation. The SDK checks grant and live evidence at provider admission and before each handoff. Buffered content policy checks the complete answer before disclosure. Prefix mode checks the cumulative answer and can terminate a stream after a partial response. Previously delivered content remains with the consumer.

The context and answer budgets count UTF-8 bytes. A provider adapter must account for its own tokens, request framing and remote timeouts. Empty or blocked retrieval bypasses the provider. Generation makes one attempt and reports policy refusal, invalid citations and failed output as typed outcomes.

## Evaluate support for cited claims

Use an explicit judge after generation. This offline example checks for a verbatim quotation in the extractive answer above.

```python
from nexrag.v1.citation_eval import evaluate_citations

report = evaluate_citations(answer, lambda claim, passages: claim in passages, max_claims=5)
assert report.supported_fraction == 1 and report.invalid == 0
```

The judge receives each answer claim and the passages it cites. The evaluator skips judging when the answer exceeds the claim limit. Exceptions and malformed judge responses count as invalid, alongside the support fraction for valid judgments. The host controls whether cited content can be shared with its chosen judge.

## Use a hosted model

Install `pip install "nexrag[openai]==1.0.0"`. Provide `OPENAI_API_KEY` through your environment and set `NEXRAG_GENERATION_MODEL` to a model that supports structured Chat Completions. This example sends the question and retrieved text to the provider and can incur charges.

```python
import asyncio
import os

from openai import AsyncOpenAI
from nexrag import AsyncNexRAG
from nexrag.v1.openai import OpenAIChatGenerator

async def main():
    async with AsyncOpenAI() as client, AsyncNexRAG() as engine:
        await engine.ingest("The Paris train leaves daily.", source="schedule")
        generator = OpenAIChatGenerator(client, os.environ["NEXRAG_GENERATION_MODEL"])
        answer = await engine.answer("When does the Paris train leave?", generator)
        if answer.status == "ok":
            print(answer.text, [item.evidence.source for item in answer.citations])
        else:
            print(answer.status)

asyncio.run(main())
```

The application owns the client. This adapter buffers one structured completion before yielding claims. For a streaming UI, handle the engine’s terminal status as well as its answer events.
