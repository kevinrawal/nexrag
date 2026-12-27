# Public SQLite publication experiment (#132)

Run from the checkout with Python 3.12. The demo uses the standard library and
a temporary directory. The second command uses the project's dev dependencies.

```sh
python -m engineering.qualification.publication_demo
uv run --extra dev pytest tests/unit/test_index_publication.py
```

The parent reader starts a fresh writer process after selecting candidates,
before fetching payloads. Expect two reads of `old` across a failed republish,
then zero deliveries during replacement and deletion races. Fresh reads see
`new` and then an empty list. The writer also exits abruptly after the first
byte and after the manifest update before commit. A changed catalog stays
unavailable through each crash until a new process rebuilds it. Any unexpected
result fails the command. The tests also exercise competing builders, restore,
membership mismatch, unsupported filters, corruption and missing files.

## Protocol and limits

[The prototype](publication.py) implements a subset of the
[proposed contract](indexed.md#publication-and-failure-contract-for-review).
Use only a dedicated local directory, public data and one collection.

* A fixture mutation replaces a document's occurrences or deletes them, advances
  the epoch and clears the manifest in one SQLite transaction. The fixture trusts
  the supplied revision. It omits ingestion conflict handling and FTS.
* A builder reserves a unique fence and takes a snapshot. The generation is
  canonical JSON containing the store incarnation, epoch, profile and every
  ordered (document, revision, position, region, SHA-256 of text) entry. The
  profile identifies the collection, schema, test encoder and partition rule.
  The builder flushes and syncs a new file, verifies exact bytes, and commits
  its name in SQLite only under the current fence and matching snapshot.
* A reader reproduces the entire expected file before accepting candidates.
  Only integer region equality or all rows are supported. It checks both the
  manifest and snapshot again under BEGIN IMMEDIATE, resolves payloads from
  SQLite and keeps the writer lock through a short, trusted, nonreentrant
  synchronous callback. An unavailable generation or lock timeout invokes no
  callback and raises `Unavailable`. An empty result invokes the callback once.
  This serializes deliveries and costs a full scan. Do not call out to providers
  or reenter the writer from the callback.
* A separate rollback-journal SQLite file holds shared read locks while builders
  and readers are active. An exclusive collector skips the whole sweep if busy.
  Process death releases pins. Keep the default journal mode and a filesystem
  supporting local SQLite locks. Continuous traffic can postpone reclamation.
* Reopen validates on every read. Rebuild from current SQLite rows and collect
  after damage. Never select a different file by age. For offline restore, stop
  workers, restore a consistent fixture.db into a fresh or existing directory
  and call `restored(root)` before restarting to recreate pin storage if needed
  and rotate the incarnation. A byte-identical
  rollback cannot be detected automatically. This tests process failure only.
  Power loss, directory durability and recovery of SQLite itself remain open.

## Ownership and handoff

For #124, indexing owns snapshot encoding and candidate identity, SQLite
storage owns authoritative mutations, manifest fencing, restore and pinning,
and retrieval owns filter validation and final delivery. Keep this fixture
outside the wheel. It adds no SDK imports, fallback, schema migration or
ranking backend. For #133, initial occurrence IDs map to documents at
position zero, preserving text and integer regions 0 through 7. Region 8
selects nothing. Map each replacement ID to the new revision of the same
document. Repeated text must keep distinct occurrence IDs. Backend ranking, tie behavior and capacity need
separate evidence before integrating this protocol.
