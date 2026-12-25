# Host authorization for a train guide

A railway's support team can search a published timetable. Its editor can replace the timetable. The application authenticates the caller and resolves the selected collection before asking NexRAG for a decision.

The example exercises the policy boundary directly. It grants permission to one document. Production code should use the document ID from its write receipt and replace the example dictionary with the application's current authority.

```python
from nexrag.v1.access import AccessDeniedError, Action, Grant, Scope, check

reader = Scope("rail", "timetables", "support-employee")
editor = Scope("rail", "timetables", "schedule-editor")
published = frozenset({"timetable-27"})

class TimetablePolicy:
    def __init__(self) -> None:
        self.permissions: dict[tuple[Scope, Action], Grant] = {
            (reader, "retrieve"): Grant("reader-1", published),
            (editor, "retrieve"): Grant("editor-1", published),
            (editor, "update"): Grant("editor-1", published),
        }

    def authorize(self, scope: Scope, action: Action) -> Grant:
        decision = self.permissions.get((scope, action))
        if decision is None:
            raise AccessDeniedError()
        return decision

policy = TimetablePolicy()
assert check(policy, reader, "retrieve").documents == published
assert check(policy, editor, "update", "timetable-27").version == "editor-1"

del policy.permissions[reader, "retrieve"]
try:
    check(policy, reader, "retrieve", "timetable-27")
except AccessDeniedError:
    print("Reader access revoked.")
else:
    raise AssertionError("The revoked reader still has access.")

assert check(policy, editor, "retrieve", "timetable-27").documents == published
```

## Integration rules

- Construct the scope from trusted application state. Do not let a model, query, URL or request body choose another principal or storage location. Bind each scope to the correct physical or logical collection.
- Grant each action independently. A reader has no implicit write, history, generation or external provider permissions. Granting access to an existing document cannot authorize creation of a new ID.
- Use exact, opaque UTF-8 strings of 1 to 128 characters for IDs and versions. Empty, whitespace-only and NUL-containing values are invalid. Identifiers are case-sensitive.
- A grant with `documents=None` permits all documents within that scope for that action. An empty `frozenset()` selects zero documents. Apply any allowlist before ranking, then check each selected document against current authority before its content leaves the trusted system.
- Rotate permission versions on every effective change. Never reuse an earlier version after revocation. A credential, bearer token or raw permissions document makes a poor version identifier.
- A timeout, malformed result or absent decision denies the operation. Keep the synchronous policy bounded and safe for concurrent calls. Avoid reentering the engine from a policy hook. Store host diagnostics separately from user-visible errors.
- A policy check captures a point in time. Already delivered content cannot be recalled. A separate authority can change after a check. Strict revocation across services requires coordination with those services.

## Run the integrated example

Run `uv run --no-project --with . python examples/scoped_retrieval.py` from the repository root. The [example](scoped_retrieval.py) warms the reader's cache, saves evidence in history and then revokes the reader while the editor retains access.

Pass scope and policy together with a local database. A protected file has its own format and cannot be opened as a public catalog. The default protected mode shares one SQLite file across tenant and collection pairs. Set `dedicated=True` at creation and on subsequent opens to reserve the file for a specific pair. The host must bind each file and identity to its authorized caller. Never expose file paths or accept principals from untrusted query text. Use OS permissions and host encryption. Direct file access bypasses the Python policy.

The protected profile rebuilds a temporary FTS5 index from the full eligible set before ranking. This isolates scores and costs linear work on a cold search. No distributed or high-volume performance guarantee is implied. Operation keys are principal-specific within a collection. Grant versions must never be reused after a permission change. Authorization runs synchronously on a worker and must be safe across threads, bounded and local. Publication checks the grant again under the writer lock. No SDK check is atomic with a change at an independent policy service.

Cache and history are optional host-owned in-memory stores. Defaults are 512 entries, 4 MiB of encoded payloads plus keys per store and a 300-second TTL. Expired records are reclaimed on use. Any publication in the collection invalidates previous history and cache generations. The host supplies a conversation ID and the last observed version to append or clear. Clearing requires a collection-wide clear grant. The operation invalidates accessible history. Inaccessible expired records can remain in memory until eviction. Logical invalidation does not erase external logs or data already delivered.
