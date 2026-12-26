"""Bounded exact search over snapshots supplied by a catalog."""

from collections.abc import Callable
from dataclasses import dataclass
from uuid import uuid4

from ._local import _MAX_DOCUMENT_CHARS, _MAX_QUERY_CHARS, _require_text
from ._vector_reuse import CatalogVersion
from .access import AccessDeniedError, Grant
from .contracts import CapabilityError, Evidence, RetrievalResult
from .hybrid import (
    Candidate,
    EmbeddingPolicy,
    Encoder,
    RankedResult,
    Snapshot,
    Strategy,
    rank_snapshot,
)
from .state import ScopeChangedError, ScopeKey


@dataclass(frozen=True, slots=True)
class ExactSnapshot:
    version: CatalogVersion
    evidence: tuple[Evidence, ...]


def search_exact(
    query: str,
    *,
    strategy: Strategy,
    encoder: Encoder | None,
    embedding_policy: EmbeddingPolicy | None,
    document_ids: frozenset[str] | None,
    source: str | None,
    top_k: int,
    load_snapshot: Callable[
        [frozenset[str] | None, frozenset[str] | None, str | None], ExactSnapshot
    ],
    current_catalog_version: Callable[[], CatalogVersion],
    scope_snapshot: Callable[[], tuple[ScopeKey, Grant]] | None = None,
    authorize_embedding: Callable[[str | None], Grant] | None = None,
) -> RankedResult:
    """Rank an exact snapshot after narrowing it to the selected authority."""
    _require_text(query, "query", _MAX_QUERY_CHARS)
    if type(top_k) is not int or not 1 <= top_k <= 100:
        raise ValueError("top_k must be between 1 and 100.")
    if strategy not in ("lexical", "dense", "hybrid"):
        raise ValueError("Choose a known ranking strategy.")
    if strategy != "lexical" and (encoder is None or not encoder.revision):
        raise ValueError("Supply a versioned encoder for dense ranking.")

    initial, grant = scope_snapshot() if scope_snapshot is not None else (None, None)
    allowed = grant.documents if grant is not None else None
    if scope_snapshot is not None and strategy != "lexical" and embedding_policy is None:
        raise CapabilityError("Protected encoding requires an explicit disclosure policy.")
    snapshot = load_snapshot(document_ids, allowed, source)
    epoch = str(snapshot.version.epoch)

    def current_version() -> str:
        if scope_snapshot is not None:
            if scope_snapshot()[0] != initial:
                raise ScopeChangedError("The permitted search snapshot changed.")
        else:
            if current_catalog_version() != snapshot.version:
                raise ScopeChangedError("The public search snapshot changed.")
        check_encoder()
        return epoch

    active_encoder = encoder if strategy != "lexical" else None
    encoder_revision = active_encoder.revision if active_encoder else None

    def check_encoder() -> None:
        if active_encoder is not None and active_encoder.revision != encoder_revision:
            raise ScopeChangedError("The configured encoder changed.")

    def encode(text: str, item: Evidence | None = None) -> tuple[float, ...] | None:
        if active_encoder is None:
            return None
        check_encoder()
        doc = item.document_id if item is not None else None
        if authorize_embedding is not None:
            authorize_embedding(doc)
        if embedding_policy is not None:
            try:
                approved_text = embedding_policy(text, item)
            except Exception:
                approved_text = None
            if (
                type(approved_text) is not str
                or not approved_text.strip()
                or len(approved_text) > _MAX_DOCUMENT_CHARS
            ):
                raise AccessDeniedError()
            text = approved_text
        if scope_snapshot is not None or embedding_policy is not None:
            current_version()
        if authorize_embedding is not None:
            authorize_embedding(doc)
        return active_encoder.encode(text)

    candidates = []
    for evidence in snapshot.evidence:
        candidates.append(Candidate(evidence, encode(evidence.text, evidence)))
    if not candidates:
        current_version()
        return RankedResult(RetrievalResult((), uuid4().hex), (), top_k)
    query_vector = encode(query)
    check_encoder()
    return rank_snapshot(
        Snapshot(epoch, tuple(candidates), encoder_revision),
        query,
        current_version=current_version,
        strategy=strategy,
        query_vector=query_vector,
        encoder=encoder_revision,
        top_k=top_k,
    )
