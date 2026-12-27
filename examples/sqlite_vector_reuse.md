# Reuse passage vectors in SQLite

`SQLiteVectorProfile` opts a managed, file-backed NexRAG SQLite catalog into reuse of unchanged passage vectors during `search_exact()`. This can avoid repeated passage encoding after warmup and across process restarts. It does not promise faster wall-clock search: SQLite lookup and validation add work, and the result depends on encoder cost, dimensions and catalog size.

## Run the offline demonstration

Use the checkout (or an installation containing this example) with Python 3.12 or later:

```bash
python examples/sqlite_vector_reuse.py
```

The script creates a temporary 1,000-passage catalog, checks cold and warm encoder call counts, opens the catalog in a subprocess, replaces and deletes documents, exercises lexical search, and purges stored vectors. It uses a tiny deterministic encoder and makes no provider calls. For a second run with an existing catalog, supply its path to the script's subprocess mode as the script does internally.

The essential setup is:

```python
from nexrag import NexRAG, SQLiteVectorProfile

profile = SQLiteVectorProfile(
    encoder_id="example/timetable",
    revision="v1",
    dimensions=2,
)
with NexRAG(database="timetable.sqlite", vector_profile=profile) as client:
    result = client.search_exact("signal", encoder=encoder)
    print(result.result.evidence)
```

The injected encoder must expose a stable, matching `revision` and `encode(text)` method that returns a vector with the configured dimensions. Keep `encoder_id`, `revision`, `dimensions`, and `input_transform_id` stable only while their meaning stays the same. Change the identity or revision when the model or preprocessing changes. The default transform identity is `identity-v1`; set `input_transform_id` explicitly if the encoder receives a stable transformed passage. Encoder identity is the caller's declaration, not automatic model verification.

## Eligibility and privacy

Reuse is opt-in and applies to dense and hybrid `search_exact()` on managed, file-backed SQLite catalogs. Passage vectors are keyed by catalog incarnation, document and revision, passage position, encoder identity and revision, dimensions, transform identity, and approved input text. Changed passages are encoded again; unchanged matching passages can be reused. The query vector is still encoded for every dense or hybrid search. Lexical search does not use passage vectors. Custom vector profiles and the default `retrieve()` path are separate.

The exact search ceiling remains 1,000 passages in the selected snapshot. Filters can reduce that selected set; increasing `SQLiteVectorProfile.max_entries` does not raise the search ceiling. The profile's vector cache defaults to 10,000 entries and can be set from 1 to 10,000. Old or unneeded entries are evicted as catalog state changes and capacity is enforced on publication.

This profile is for public content. Default, protected, and custom disclosure-policy requests do not read or write the reuse store; those requests follow their existing retrieval and disclosure paths. Use the protected collection APIs and policy controls for protected data.

## Disk and purge

The SQLite catalog stores additional vector rows, so disk use grows with the number of cached passages and vector dimensions. As a rough raw payload estimate, `entries × dimensions × 8` bytes covers binary64 components only; SQLite tables, indexes and page overhead add to that. The qualification fixture added 462,848 bytes at 1,000 passages and two dimensions. Treat that as one synthetic measurement, not a sizing guarantee.

`client.purge_vectors()` removes stored vectors from every profile in that catalog and returns the number of rows removed. It leaves source documents and revisions intact. The next dense or hybrid search will encode eligible passages again. Back up and size the SQLite file according to your own catalog and retention needs.

## Compatibility and measured limits

The qualification run verified that a catalog seeded by the published NexRAG 1.0.0 wheel could be opened, searched and updated by a candidate 1.1.0 client. This is same-catalog compatibility for that tested version pair; keep your own backups before upgrading.

Across 27 synthetic benchmark scenarios, exact retrieval outputs matched the baseline. At 1,000 passages, cold dense and hybrid searches made 1,001 encoder calls; a warm search made one query-encoder call. Yet warm latency increased in the reported run because the cheap synthetic encoder made SQLite work dominant. This demonstrates avoided passage encoding, not guaranteed latency savings. Hardware, encoder cost, vector dimensions and workload affect wall time and disk use. See the [qualification report](../engineering/qualification/vector-reuse.md) for results and reproduction details.

Until 1.1.0 is published, install the supported release with `pip install nexrag==1.0.0`; that version does not include this opt-in API. The changelog records the pending 1.1.0 feature.
