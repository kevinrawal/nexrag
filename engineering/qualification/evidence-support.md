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
