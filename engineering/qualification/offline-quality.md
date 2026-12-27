# Offline retrieval and citation quality

## Predeclared indexed experiment (#143)

Keep the existing 18 evaluation queries and fixture gates fixed at k=5.
Require recall >= 0.8, no-answer accuracy 1.0, invalid rate <= 0.05,
provider spend <= $0 and separate citation support >= 0.4. Report all
answerable queries left empty (false abstentions) as recall losses.
For a host-only policy, take the maximum top-1 indexed dense score on the
four separate no-answer queries in `dense_calibration`. Keep the entire
top-k list only if its best score strictly exceeds that cutoff. Fail
calibration if any example lacks a valid scored result. This is the lowest
strict cutoff rejecting all observed negatives. Do not tune on evaluation.

`examples/quality_corpus.json` is a small redistributable mixed workload: 18
queries over 18 logical transit documents (20 revisions), including aliases,
overlapping evidence, two deliberately unanswerable questions, and two documents
replaced with newer revisions. `relevant_ids` use stable `logical-id@revision`
labels. The runner ingests the first revision and applies later revisions through
`NexRAG.update`, then maps SDK evidence back to those fixture labels.

The four calibration queries and four supplemental transit questions are
outside the 18-case gate. Version 1 fixtures without `dense_calibration`
still run BM25, exact lexical, exact hybrid and citation checks without
NumPy. They report `dense_policy` as null. To include the indexed paths,
provide a nonempty `dense_calibration` list of no-answer cases and install
the indexed extra. The additional `transit_no_answer` list is optional.
IDs and tokenized queries must be distinct across all sets.

## Reproduce

```sh
uv run --frozen --extra indexed python engineering/qualification/offline_quality.py
uv run --frozen --extra dev python -m pytest tests/unit/test_offline_quality.py
```

The report prints JSON and exits 1 if any gate fails, as expected here.
Use `--top-k 1` or `--fixture PATH` for other experiments. Each row records
expected labels and ranked hits with revision, passage position and score.
An invalid observation has null hits and contributes to the invalid rate.
An empty list is a valid abstention. Scores are specific to each strategy.

## Results at k=5

| Strategy | Recall | No-answer accuracy | False abstentions / 16 | Decision |
| --- | ---: | ---: | ---: | --- |
| BM25 | 1 | 1 | 0 | Go |
| Exact lexical | 1 | 1 | 0 | Go |
| Exact hybrid | 1 | 0 | 0 | No-go |
| Indexed lexical | 1 | 1 | 0 | Go |
| Indexed dense | 0.875 or 0.9375 | 0 | 0 | No-go |
| Indexed dense with host policy | 0.625 | 1 | 6 | No-go |

All strategies had zero invalid retrievals and $0 provider spend. Indexed
lexical uses SQLite FTS5. The runner builds the dense index after the last
revision. Indexed dense returned five neighbors for both unanswerable
questions. The top hits were `payments@r2` (0.181568) for `unknown-planet`
and `holiday@r1` (0.072739) for `unknown-medical`.

Raw dense recall was 0.875 on the first run and 0.9375 on a repeat.
For `engineering-work`, two scores are positive and seven tie at zero,
including `maintenance@r1`. The SDK breaks ties in catalog order by
generated document ID, so that passage can enter or miss the last three
slots. The report preserves the actual top five. Neither decision changes.

The cutoff of 0.249136 (rounded, from `cal-parking`) rejected both but
also suppressed relevant results for `failed-signals`, `dogs`,
`reserved-seat` and `payment-current`. It also rejected `bike-alias`
(already missed by raw dense) and `engineering-work` (the boundary tie).
The policy fails the recall gate.

### Additional diagnostic after evaluation

All three indexed variants abstained on **0 of 4** in-domain questions
about missing facts. Dense top scores were 0.265144 for fare price,
0.425922 for the refund deadline, 0.407407 for rack capacity and 0.367065
for shuttle frequency. Each retrieved a related passage without the
requested fact. The two off-topic results do not generalize. This subgroup
is reported separately in `transit_no_answer_diagnostic` and did not change
the cutoff or gates. The lexical go decision applies only to the original
fixture. None of these paths demonstrated reliable no-answer handling.

## Interpretation

The host policy is confined to this script. Dense scores measure vector
similarity and cannot establish answerability. The local `quality-hash-v1`
encoder hashes signed unigrams and bigrams into 128 dimensions using
Python regex `[a-z0-9]+`. This probe does not qualify a trained encoder,
remote providers, production token budgets or provider prices. The printed
p95 includes local query and reporting overhead and is diagnostic only.

Citation support is independent of retrieval. The substring judge
supported two of five claims (0.4), rejecting three cited-but-unsupported
claims including a zero-overlap claim with two passages. One judge
exception and one non-boolean judgment were reported separately as invalid.
This checks the fixture labels without evaluating semantic entailment.
