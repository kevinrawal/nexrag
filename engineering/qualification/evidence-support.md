# Evidence sufficiency experiment (#146)

## Frozen design

Use the #143 corpus plus these synthetic notices. Search each question once
with indexed lexical and offline hash dense at k=5 after all updates.
Each pair contains a slice, positive evidence label, positive and negative.
Candidate fields after the question are normalized subject and property,
date, quantity and unit. Assume these inputs from a host. Reuse only the
four supplemental #143 questions as separate regression negatives.
Do not tune on these pairs.

Raw emits the fixed candidate given any hit and cites all hits. Checked
requires an active retrieved notice with matching subject and property,
unambiguous ISO date, number and explicit unit together. No conversions.
Gold support requires the positive label among citations on a positive case.
Score each strategy and policy independently on pooled fresh cases.
Require recall >= 80% of positives, supported answers >= 80% of positives,
false abstentions <= 20% of positives, zero unsupported emissions, zero
invalid retrievals or judgments and zero provider spend. Require zero
unsupported emissions and invalid results separately on regressions.
Report slices and nearest-rank p95 descriptively. No latency gate.

## Reproduce

From the repository root with indexed and dev extras installed, run

    python -m engineering.qualification.evidence_support
    python -m pytest -q engineering/qualification/test_evidence_support.py

JSON includes ranked texts, candidate fields, decisions and per-slice counts.
Exit 1 if either checked strategy fails. Raw is a comparator. Design and
fixture frozen in 882c26f before the first run on Python 3.12.1, NumPy 2.4.6,
Windows. No adjustment after evaluation.

## First run

Both checked strategies pass the pooled and regression gates. Both raw
policies fail. Recall counts positive labels in the top five. S, U and F
count supported answers, unsupported answers and false abstentions.
Times are raw / checked p95 in ms.

| Index | Slice | Recall | Raw S/U/F | Checked S/U/F | p95 ms |
| --- | --- | --- | --- | --- | --- |
| Lexical | Fresh | 8/8 | 8/8/0 | 8/0/0 | 7.674 / 7.708 |
| Lexical | Revision | 2/2 | 2/2/0 | 2/0/0 | 7.674 / 7.708 |
| Lexical | Unit | 2/2 | 2/2/0 | 2/0/0 | 5.951 / 5.987 |
| Lexical | Date | 2/2 | 2/2/0 | 2/0/0 | 6.906 / 6.924 |
| Lexical | Paraphrase | 2/2 | 2/2/0 | 2/0/0 | 6.090 / 6.117 |
| Lexical | Prior | n/a | 0/4/0 | 0/0/0 | 5.728 / 5.754 |
| Dense | Fresh | 7/8 | 7/9/0 | 7/0/1 | 14.430 / 14.448 |
| Dense | Revision | 2/2 | 2/2/0 | 2/0/0 | 14.430 / 14.448 |
| Dense | Unit | 2/2 | 2/2/0 | 2/0/0 | 12.239 / 12.270 |
| Dense | Date | 2/2 | 2/2/0 | 2/0/0 | 12.984 / 13.014 |
| Dense | Paraphrase | 1/2 | 1/3/0 | 1/0/1 | 13.334 / 13.367 |
| Dense | Prior | n/a | 0/4/0 | 0/0/0 | 12.812 / 12.836 |

Zero invalid retrievals or checked judgments in every slice. Raw has no
judge. Invalid results fail the gate and count separately from refusals.
No provider calls, hence $0 provider spend throughout. Local compute
cost unknown. Checked times add the per-question check to the same search
and validation time. Fresh check-only p95 was 0.067 ms lexical and 0.042 ms
dense. These tiny samples make p95 the maximum. Indexing, candidate creation
and any generation are excluded.

Dense missed lake@r1 for “How many two-wheelers can board at Amber Lake on
May 12 2026?” Its top five were dock, grove, park, port and accessibility-faq.
Releasing nine bikes without that citation was unsupported. Checking withheld
it, failing the paraphrase slice at 50% recall. The 128-dimensional signed
hash encoder is untrained and tied rankings can vary with generated IDs.

### Two lexical decisions

- “What is the Slate Port parking fee for April 3 2026?” Answer 6 USD.
  The first hit port@r1 (12.6891) says “Slate Port parking fee on 2026-04-03 is 6 USD.”
- “What is the Jet Dock parking fee for April 3 2026?” Abstain.
  First hit dock@r1 (12.6891) says “Jet Dock parking fee on 03/04/2026 is 6 USD.”
  Either March 4 or April 3 is plausible, and the second hit port@r1
  (6.2843) names another location.

### Recommendation

Use only as a host recipe for controlled notices with trusted normalization
and current revision metadata. The fixture supplies the property and proposed
answer even for paraphrases. A label is sufficient for scoring only because
each positive has one fixed correct candidate. The check never sees labels
or question IDs. Free text, including the four prior probes, fails closed
outside the grammar. This says little about recall on ordinary prose.
Test independently extracted claims, conflicting sources and prose positives
on another unseen set before considering broader use. No SDK change.
