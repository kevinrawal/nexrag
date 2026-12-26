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
