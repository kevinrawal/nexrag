"""Authority decisions are scope-specific, immutable and refreshed for each boundary."""

from dataclasses import FrozenInstanceError
from typing import get_args

import pytest

from nexrag.v1.access import AccessDeniedError, Action, Grant, Scope, check

SCOPE = Scope("rail", "guides", "editor")


class Host:
    def __init__(self) -> None:
        self.decisions: dict[tuple[Scope, Action], Grant] = {}
        self.calls = 0

    def authorize(self, scope: Scope, action: Action) -> Grant:
        self.calls += 1
        return self.decisions[scope, action]


@pytest.mark.parametrize("action", get_args(Action))
def test_every_action_needs_its_own_current_grant(action: Action) -> None:
    authority = Host()
    key = SCOPE, action
    target = "guide" if action in ("update", "delete") else None
    with pytest.raises(AccessDeniedError):
        check(authority, SCOPE, action, target)
    authority.decisions[key] = Grant("first")
    assert check(authority, SCOPE, action, target) == Grant("first")
    authority.decisions[key] = Grant("second")
    assert check(authority, SCOPE, action, target) == Grant("second")
    del authority.decisions[key]
    with pytest.raises(AccessDeniedError):
        check(authority, SCOPE, action, target)
    assert authority.calls == 4


def test_scope_boundaries_and_denial_redaction() -> None:
    authority = Host()
    grant = Grant("restricted-version", frozenset({"private-document"}))
    authority.decisions[SCOPE, "retrieve"] = grant
    assert check(authority, SCOPE, "retrieve", "private-document") == grant
    for other in (
        Scope("other", "guides", "editor"),
        Scope("rail", "other", "editor"),
        Scope("rail", "guides", "other"),
    ):
        with pytest.raises(AccessDeniedError) as caught:
            check(authority, other, "retrieve", "private-document")
        assert caught.value.stage == "authorize"
        assert caught.value.__cause__ is caught.value.__context__ is None
        assert "private" not in repr(caught.value)
        assert "other" not in str(caught.value)
    with pytest.raises(AccessDeniedError):
        check(authority, SCOPE, "delete", "private-document")
    assert repr(SCOPE) == "Scope()"
    assert repr(grant) == "Grant()"


@pytest.mark.parametrize(
    "action", ["retrieve", "receipt", "update", "delete", "session", "generate"]
)
def test_document_allowlist_and_empty_grant(action: Action) -> None:
    authority = Host()
    key = SCOPE, action
    permission = Grant("one", frozenset({"guide"}))
    authority.decisions[key] = permission
    assert check(authority, SCOPE, action, "guide") == permission
    with pytest.raises(AccessDeniedError):
        check(authority, SCOPE, action, "Guide")
    authority.decisions[key] = Grant("two", frozenset())
    with pytest.raises(AccessDeniedError):
        check(authority, SCOPE, action, "guide")
    if action in ("update", "delete"):
        with pytest.raises(AccessDeniedError):
            check(authority, SCOPE, action)
    else:
        assert check(authority, SCOPE, action).documents == frozenset()


def test_ingest_requires_permission_to_create_new_ids() -> None:
    authority = Host()
    authority.decisions[SCOPE, "ingest"] = Grant("v", frozenset({"guide"}))
    with pytest.raises(AccessDeniedError):
        check(authority, SCOPE, "ingest")
    with pytest.raises(AccessDeniedError):
        check(authority, SCOPE, "ingest", "guide")


def test_policy_failure_and_invalid_responses_are_denials() -> None:
    class Offline:
        def authorize(self, scope: Scope, action: Action) -> Grant:
            raise TimeoutError("host-only diagnostic")

    class Unusable:
        async def authorize(self, scope: Scope, action: Action) -> Grant:
            return Grant("async")

    class Unknown:
        def authorize(self, scope: Scope, action: Action) -> bool:
            return True

    for provider in (None, Offline(), Unusable(), Unknown()):
        with pytest.raises(AccessDeniedError) as caught:
            check(provider, SCOPE, "retrieve")
        assert caught.value.__cause__ is caught.value.__context__ is None
        assert "host-only" not in repr(caught.value)
    authority = Host()
    with pytest.raises(AccessDeniedError):
        check(authority, SCOPE, "admin")
    with pytest.raises(AccessDeniedError):
        check(authority, None, "retrieve")
    with pytest.raises(AccessDeniedError):
        check(authority, SCOPE, "retrieve", "  ")
    assert authority.calls == 0


@pytest.mark.parametrize("invalid", ["", " \t", "x" * 129, "a\x00b", "\ud800", 1, None])
def test_invalid_identifiers_and_versions_are_rejected(invalid: object) -> None:
    with pytest.raises(ValueError):
        Scope(invalid, "ok", "ok")
    with pytest.raises(ValueError):
        Scope("ok", invalid, "ok")
    with pytest.raises(ValueError):
        Scope("ok", "ok", invalid)
    with pytest.raises(ValueError):
        Grant(invalid)
    with pytest.raises(ValueError):
        Grant("version", frozenset({invalid}))


def test_values_are_immutable_and_exact() -> None:
    version = "猫" * 128
    ids = {"one"}
    with pytest.raises(ValueError):
        Grant(version, ids)
    grant = Grant(version, frozenset(ids))
    ids.add("two")
    assert grant.version == version
    assert grant.documents == frozenset({"one"})
    assert Scope("a", "b", "c") != Scope("a", "b", "C")
    with pytest.raises(FrozenInstanceError):
        grant.documents = None
    with pytest.raises(FrozenInstanceError):
        SCOPE.tenant = "other"
