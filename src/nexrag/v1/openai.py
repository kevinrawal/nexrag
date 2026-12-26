"""A host-owned OpenAI Chat Completions client for cited answers."""

from __future__ import annotations

import json
import math
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from nexrag.exceptions import NexRAGError

from .generation import Delta, Prompt

if TYPE_CHECKING:
    from openai import AsyncOpenAI

_RESPONSE_SCHEMA: Final = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["text", "citations"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["claims"],
    "additionalProperties": False,
}


class ModelResponseError(NexRAGError):
    """The configured model could not produce a usable cited response."""


@dataclass(frozen=True, slots=True)
class OpenAIChatGenerator:
    """Buffer one schema-validated completion from a borrowed async client.

    Choose a model that supports Chat Completions structured output. The
    caller controls endpoint, credentials, network, and client ownership.
    """

    client: AsyncOpenAI = field(repr=False)
    model: str
    max_completion_tokens: int = 512
    timeout_seconds: float = 20.0

    def __post_init__(self) -> None:
        if type(self.model) is not str or not self.model.strip() or len(self.model) > 128:
            raise ValueError("Select a model identifier.")
        if (
            type(self.max_completion_tokens) is not int
            or not 1 <= self.max_completion_tokens <= 8192
        ):
            raise ValueError("Use a completion cap between 1 and 8192 tokens.")
        if not math.isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 120:
            raise ValueError("Use a finite timeout between 0 and 120 seconds.")

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Delta, None]:
        data = json.dumps(
            {
                "question": prompt.question,
                "passages": [{"id": item.id, "text": item.text} for item in prompt.passages],
            },
            ensure_ascii=False,
        )
        try:
            response = await self.client.with_options(
                max_retries=0, timeout=self.timeout_seconds
            ).chat.completions.create(
                model=self.model,
                max_completion_tokens=self.max_completion_tokens,
                messages=[
                    {"role": "system", "content": prompt.instruction},
                    {"role": "user", "content": data},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "grounded_answer",
                        "strict": True,
                        "schema": _RESPONSE_SCHEMA,
                    },
                },
            )
            choice = response.choices[0]
            raw = choice.message.content
            if (
                choice.finish_reason != "stop"
                or choice.message.refusal
                or raw is None
                or len(raw) > 262_144
            ):
                raise ValueError
            parsed = json.loads(raw)
            if type(parsed) is not dict or set(parsed) != {"claims"}:
                raise ValueError
            claims = parsed["claims"]
            if type(claims) is not list or not 1 <= len(claims) <= 100:
                raise ValueError
            deltas: list[Delta] = []
            size = 0
            for claim in claims:
                if type(claim) is not dict or set(claim) != {"text", "citations"}:
                    raise ValueError
                text, ids = claim["text"], claim["citations"]
                if (
                    type(text) is not str
                    or not text.strip()
                    or type(ids) is not list
                    or not ids
                    or len(ids) > len(prompt.passages)
                    or any(type(i) is not int or not 1 <= i <= len(prompt.passages) for i in ids)
                    or len(ids) != len(set(ids))
                ):
                    raise ValueError
                fragment = (" " if deltas else "") + text
                size += len(fragment.encode())
                if size > prompt.output_bytes:
                    raise ValueError
                deltas.append(Delta(fragment, tuple(ids)))
        except Exception:
            raise ModelResponseError(
                "Model completion failed or returned invalid cited output."
            ) from None
        for delta in deltas:
            yield delta
