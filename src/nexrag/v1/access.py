"""Host-supplied identity and fresh authorization for a protected operation."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Literal, Protocol, get_args

from nexrag.exceptions import NexRAGError

Action = Literal[
    "ingest",
    "update",
    "delete",
    "receipt",
    "retrieve",
    "session",
    "clear",
    "generate",
    "embed",
    "rerank",
    "evaluate",
]
_ACTIONS = frozenset(get_args(Action))


class AccessDeniedError(NexRAGError):
    """The action was denied or its authorization could not be established."""

    def __init__(self) -> None:
        super().__init__("Access denied.", stage="authorize")


def _valid(value: str) -> bool:
    if type(value) is not str or not 1 <= len(value) <= 128 or not value.strip() or "\x00" in value:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class Scope:
    """Trusted identifiers supplied together by the authenticated host."""

    tenant: str = field(repr=False)
    collection: str = field(repr=False)
    principal: str = field(repr=False)

    def __post_init__(self) -> None:
        if not all(_valid(value) for value in (self.tenant, self.collection, self.principal)):
            raise ValueError("Scope requires valid tenant, collection and principal IDs.")


@dataclass(frozen=True, slots=True)
class Grant:
    """A current decision for one action in one scope.

    None covers all documents in this collection. An empty set covers none.
    The version must change when the effective permissions change.
    """

    version: str = field(repr=False)
    documents: frozenset[str] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not _valid(self.version):
            raise ValueError("Invalid permission version.")
        if self.documents is not None and (
            type(self.documents) is not frozenset or not all(map(_valid, self.documents))
        ):
            raise ValueError("Document restrictions require a frozenset of valid IDs.")


class Policy(Protocol):
    """A synchronous host authority. Raise AccessDeniedError to refuse an action."""

    def authorize(self, scope: Scope, action: Action) -> Grant: ...


def check(policy: Policy, scope: Scope, action: Action, document_id: str | None = None) -> Grant:
    """Authorize one boundary. Callers must apply returned restrictions before ranking.

    Check a receipt's target once resolved and recheck every contributing
    document before disclosure. A fresh decision never widens a prior selection.
    """
    if (
        type(scope) is not Scope
        or type(action) is not str
        or action not in _ACTIONS
        or (document_id is not None and not _valid(document_id))
        or (action in ("update", "delete") and document_id is None)
    ):
        raise AccessDeniedError()
    try:
        grant = policy.authorize(scope, action)
        if type(grant) is Grant:
            allowed = grant.documents
            if allowed is None or (
                action != "ingest" and (document_id is None or document_id in allowed)
            ):
                return grant
        elif inspect.iscoroutine(grant):
            grant.close()
    except Exception:
        # Leave the exception handler before raising. The original error may
        # contain private host details, even in its chained exception context.
        pass
    raise AccessDeniedError()
