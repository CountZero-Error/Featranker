# Family disagreement study

Protocol fixed on 2026-12-14 before the first study run. The tested package
is FeatRanker 2.1.0 at `f5f4cdc309cc1631fafe5f9bbcd783e25abfcb38`.
The historical results were known when the protocol was written.

## Decision

With the fast preset, joint shadows and the original classification design,
require the existing two-family rule to retain **both** interaction columns
in at least 27 of 30 fresh runs. In the matching pure-noise classification
design, require at most 5% of the 300 input groups to pass this rule. A run
with no consensus selects nothing. Report the fraction of runs selecting
any noise separately. An error or missing run cannot pass the primary check.
Harder designs and real-world differences are descriptive.

Flag groups with overall above-shadow share strictly below 0.5 that have
at least two families with individual shares strictly above 0.5. The rule
uses resampled evidence, including the original denominator over all splits.
Measure what the flags add beyond the overall rule. Family disagreement
alone cannot identify an interaction.

Only add a descriptive summary finding if both checks pass, the existing
API stays compatible and incremental cost is at most 10% of ranking time.
Use the median of per-report ratios on the 30 primary reports, timing the
additional rule on saved evidence with repeated calls. Require zero added
fits and predictions. Otherwise retain the evidence and omit the finding.

## Synthetic experiment

1. Replay the [archived calibration](results/20261120-calibration.json)
   with its original 10 signal and 20 null seeds and compare selections.
2. Use fresh seeds 200 through 229, regression and binary classification,
   fast and tree presets, joint and independent shadows. Use 1,000 rows,
   10 columns, the calibration script's repeated five-fold splits (twice),
   10 permutation repeats, R² and ROC AUC. Apply the existing share and
   family-count rules (1, 2 and 3) to the same report. Keep the q rule
   for comparison with the archive.
3. Use the original signal, doubled noise and independent null generators.
   For the correlated case replace the first noise column with a neutral
   proxy of c at population correlation 0.9. For XOR replace the product
   term with +2 for opposite signs and −2 otherwise. For the additive
   control replace it with √2 × (c + d). Use independent draws seeded by
   [seed, 308] for the proxy or the new residuals and class draws. Keep
   all other terms, column roles and the seeded column permutation.
4. Report paired recovery, individual feature recall, selected noise,
   disagreement, timing, missing evidence and failures. Do not pool the
   primary result with other designs. This is 240 replay and 1,440 fresh
   ranking runs. Model settings and thresholds stay fixed.

## Real data

Use the [audit rerun](results/realdata/realdata-20261212-audit.json) and
[original study](realdata/PREREG.md) for datasets, pipeline settings and
scoring. Split 70/30 with seeds 0, 1, 2, stratifying classification. Fit
one fast ranking with joint shadows per outer training set using five folds,
five repeats, median imputation and both row caps at 5,000.

Compare all columns, overall share ≥0.5, at least two supporting families
and the union of both selections. Freeze all four masks before scoring on
untouched rows. Fit linear, 200-tree forest and histogram boosting pipelines
per mask. Score empty selections with the original dummy convention and
record them. Retain all errors and missing scores.

Pilot letter, ozone-level-8hr, us_crime and elevators first. Require 36
complete matched comparisons, correct shapes, no ranking failures and
agreement within 1e-9 with archived full and overall-share scores and
identical overall-share widths before adding the other nine datasets.
Preserve the pilot unchanged. The full study has 468 outcomes and 117
matched comparisons. Report mean paired differences across three complete
seeds per dataset and model, with inclusive ±0.01 bands. In particular,
compare the union with the overall rule and report how often the mask
changed. Mixed outcomes do not block descriptive reporting.

## Reproduction

Run from the checkout with the archived calibration environment and a
frozen export of the package. Set native thread limits and use independent
workers over runs. The real-data pilot may run alongside the synthetic
study. Checkpoints are scoped to the inputs and stage. Repeat a command
to resume a stopped run.

```bash
mkdir -p frozen
git archive f5f4cdc309cc1631fafe5f9bbcd783e25abfcb38 featranker pyproject.toml | tar -xf - -C frozen
export PYTHONPATH="$PWD/frozen:$PWD" LOKY_MAX_CPU_COUNT=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python benchmarks/family_study.py replay --out family-results --workers 6
python benchmarks/family_study.py synthetic --out family-results --workers 6
python benchmarks/family_study.py pilot --out family-results --workers 3
python benchmarks/family_study.py real --out family-results --workers 3
```
