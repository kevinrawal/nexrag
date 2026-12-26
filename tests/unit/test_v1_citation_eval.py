from collections.abc import AsyncGenerator

from nexrag.v1 import NexRAG
from nexrag.v1.citation_eval import evaluate_citations
from nexrag.v1.generation import Delta, ExtractiveGenerator, Prompt


def test_support_is_evaluated_separately_from_citation_validity() -> None:
    with NexRAG() as engine:
        engine.ingest("Paris trains leave daily")
        answer = engine.answer("Paris", ExtractiveGenerator())
    supported = evaluate_citations(answer, lambda claim, sources: claim in sources)
    unsupported = evaluate_citations(answer, lambda claim, sources: False)
    invalid = evaluate_citations(answer, lambda claim, sources: "probably")
    assert supported.supported_fraction == 1 and supported.evaluated == 1
    assert unsupported.supported_fraction == 0 and unsupported.evaluated == 1
    assert invalid.invalid == 1 and invalid.supported_fraction is None


def test_judge_claim_cap_and_failed_call_keep_support_metrics_separate() -> None:
    class QuoteEachPassage:
        async def stream(self, prompt: Prompt) -> AsyncGenerator[Delta, None]:
            for passage in prompt.passages:
                yield Delta(passage.text + "\n", (passage.id,))

    with NexRAG() as engine:
        engine.ingest("Paris trains leave daily.")
        engine.ingest("Paris trains depart from platform two.")
        answer = engine.answer("Paris trains", QuoteEachPassage())
    assert answer.status == "ok" and len(answer.claims) == 2

    judged_passages: list[tuple[str, ...]] = []

    def judge(claim: str, passages: tuple[str, ...]) -> bool:
        judged_passages.append(passages)
        if len(judged_passages) == 1:
            raise RuntimeError("Judge service failed")
        return claim.strip() in passages

    capped = evaluate_citations(answer, judge, max_claims=1)
    assert judged_passages == []
    assert capped.invalid == 2 and capped.evaluated == 0 and capped.supported_fraction is None

    report = evaluate_citations(answer, judge, max_claims=2)
    assert judged_passages == [
        ("Paris trains leave daily.",),
        ("Paris trains depart from platform two.",),
    ]
    assert report.invalid == 1 and report.evaluated == 1
    assert report.supported == 1 and report.supported_fraction == 1
