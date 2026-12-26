from nexrag.v1 import NexRAG
from nexrag.v1.citation_eval import evaluate_citations
from nexrag.v1.generation import ExtractiveGenerator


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
