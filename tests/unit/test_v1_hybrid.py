"""Tests for common predicates, rank fusion and active publication checks."""

import pytest

from nexrag.v1 import Evidence, ScopeChangedError
from nexrag.v1.hybrid import Candidate, Snapshot, rank_snapshot


def candidate(doc: str, text: str, vector: tuple[float, ...], source: str = "guide") -> Candidate:
    return Candidate(Evidence(doc, "r1", source, text, 0, 0), vector)


def test_strategies_apply_same_filter_before_limit() -> None:
    snapshot = Snapshot(
        "v1",
        (
            candidate("a", "Paris train", (0.0, 1.0)),
            candidate("b", "Paris", (1.0, 0.0)),
            candidate("hidden", "Paris train", (1.0, 0.0), "private"),
        ),
        "fixture",
    )
    lexical = rank_snapshot(snapshot, "Paris train", current_version=lambda: "v1", source="guide")
    assert [e.document_id for e in lexical.result.evidence] == ["a", "b"]
    assert lexical.underfilled
    for strategy in ("dense", "hybrid"):
        result = rank_snapshot(
            snapshot,
            "Paris train",
            current_version=lambda: "v1",
            source="guide",
            strategy=strategy,
            query_vector=(1.0, 0.0),
            encoder="fixture",
        )
        assert {e.document_id for e in result.result.evidence} == {"a", "b"}
        assert result.underfilled
        if strategy == "hybrid":
            assert result.branch_ranks == ((1, 2), (2, 1))
            assert result.result.evidence[0].score == pytest.approx(1 / 61 + 1 / 62)


def test_publication_change_rejects_old_snapshot_at_handoff() -> None:
    snapshot = Snapshot("v1", (candidate("a", "Paris", (1.0,)),))
    versions = iter(("v1", "v2"))
    with pytest.raises(ScopeChangedError):
        rank_snapshot(snapshot, "Paris", current_version=lambda: next(versions))
    updated = Snapshot("v2", (candidate("a", "Berlin", (1.0,)),))
    assert not rank_snapshot(updated, "Paris", current_version=lambda: "v2").result.evidence


def test_encoder_and_vectors_must_match() -> None:
    snapshot = Snapshot("v1", (candidate("a", "Paris", (1.0,)),), "fixture")
    with pytest.raises(ValueError, match="snapshot encoder"):
        rank_snapshot(
            snapshot,
            "Paris",
            current_version=lambda: "v1",
            strategy="dense",
            query_vector=(1.0,),
            encoder="other",
        )
    with pytest.raises(ValueError, match="finite"):
        rank_snapshot(
            snapshot,
            "Paris",
            current_version=lambda: "v1",
            strategy="dense",
            query_vector=(float("nan"),),
            encoder="fixture",
        )


def test_managed_profile_observes_replacements_and_pre_rank_filters(tmp_path) -> None:
    from nexrag.v1 import NexRAG

    class CityEncoder:
        revision = "city-v1"

        def encode(self, text: str) -> tuple[float, ...]:
            return (1.0, 0.0) if "Paris" in text else (0.0, 1.0)

    with NexRAG(database=tmp_path / "guide.sqlite") as engine:
        first = engine.ingest("Paris route", source="guide", operation_key="create")
        engine.ingest("Paris express", source="other", operation_key="other")
        for strategy in ("lexical", "dense", "hybrid"):
            result = engine.search_exact(
                "Paris", encoder=CityEncoder(), strategy=strategy, source="guide", top_k=1
            )
            assert result.result.evidence[0].document_id == first.document_id
        assert first.active_revision
        second = engine.update(
            first.document_id,
            "Berlin route",
            expected_revision=first.active_revision,
            operation_key="edit",
        )
        updated = engine.search_exact("Berlin", encoder=CityEncoder(), source="guide")
        assert [item.revision for item in updated.result.evidence] == [second.active_revision]
        assert not engine.search_exact("Paris", strategy="lexical", source="guide").result.evidence


def test_protected_hybrid_filters_before_encoder_and_checks_egress(tmp_path) -> None:
    from nexrag.v1 import AccessDeniedError, CapabilityError, Grant, NexRAG, Scope

    class Authority:
        allowed = None

        def authorize(self, scope, action):
            if scope.principal == "auditor" and action in ("retrieve", "embed"):
                return Grant("restricted", self.allowed if action == "retrieve" else None)
            return Grant("owner")

    class Spy:
        revision = "fixture"

        def __init__(self):
            self.seen = []

        def encode(self, text):
            self.seen.append(text)
            return (1.0, 0.0)

    authority, spy = Authority(), Spy()
    location = tmp_path / "shared.db"
    with (
        NexRAG(
            database=location, scope=Scope("rail", "guides", "owner"), policy=authority
        ) as owner,
        NexRAG(
            database=location, scope=Scope("rail", "guides", "auditor"), policy=authority
        ) as auditor,
        NexRAG(
            database=location, scope=Scope("other", "guides", "owner"), policy=authority
        ) as other,
    ):
        item = owner.ingest("Paris confidential", operation_key="allowed")
        owner.ingest("Paris employee-only", operation_key="hidden")
        other.ingest("Paris foreign", operation_key="foreign")
        authority.allowed = frozenset({item.document_id})
        with pytest.raises(CapabilityError):
            auditor.search_exact("Paris", encoder=spy)
        with pytest.raises(AccessDeniedError):
            auditor.search_exact("Paris", encoder=spy, embedding_policy=lambda *args: "")
        result = auditor.search_exact(
            "Paris",
            encoder=spy,
            embedding_policy=lambda text, item: text.replace("confidential", "[redacted]"),
        )
        assert spy.seen == ["Paris [redacted]", "Paris"]
        assert [hit.document_id for hit in result.result.evidence] == [item.document_id]
