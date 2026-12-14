# Final validation of the live family disagreement finding

Protocol frozen on 2026-12-14, before running the pilot. The published
FeatRanker 2.2.0 source is `3a5eed94c1d340468cc66f0cd6240c055083e09e`.
Earlier results on these data were known. This is a descriptive comparison
on familiar splits. A loss, a tie or no findings ends the study just as a
gain does. No thresholds will be tuned.

## Question and design

How much does adding only the groups actually flagged by
`Report.summary()` change held-out scores relative to the overall share
selection and to all columns? The earlier [family study](FAMILIES.md)
tested a union of rules. The live finding can withhold support.

Use the same [13 OpenML datasets](realdata/PREREG.md), environment,
70/30 splits and seeds 0, 1 and 2, stratifying classification. Fit one
`fast` selector per training partition with median imputation, joint
shadows, five folds, five repeats and both row caps at 5,000. Freeze
three masks before scoring.

- `all` retains every column.
- `share` takes the fitted selector's support at `min_shadow_share=0.5`.
- `plus` adds all members of each group named by `family_disagreement`
  in the fitted report. Preserve input order. Never infer additions from
  family counts. Record splits without votes and any rule candidates
  withheld by the diagnostic separately from ordinary no-flag outcomes.

Evaluate each mask on the same untouched rows with the original linear,
200-tree random forest and histogram boosting pipelines. Use balanced
accuracy for classification and R² for regression. Reuse identical scores
within a model and split. Explicitly identify empty masks scored by the
original dummy convention. Keep failed scores missing and retain errors.

## Checks and stopping rule

Start with letter, ozone-level-8hr, us_crime and elevators. Require all
12 distinct dataset/seed runs and 36 complete matched model comparisons,
expected shapes, successful rankings and finite scores. Require exact
agreement with the [saved share masks](results/families-20261214/real.json)
and agreement within 1e-9 with the [audit](results/realdata/realdata-20261212-audit.json)
full and share scores, including the recorded widths. Verify that the saved
evidence replays the live findings. Preserve the pilot unchanged, then
run the other nine datasets and apply the same checks to the combined
39 rankings, 117 comparisons and 351 scores. A checkpoint belongs only
to the recorded source, inputs, protocol and dependency versions.

Report plus minus share, plus minus all and share minus all. Average
paired differences over all three seeds per dataset and model. Count
incomplete comparisons separately. Use the existing inclusive ±0.01 band
with 1e-9 numerical tolerance. Publish column counts, flag coverage,
abstentions, errors, timings and all outcomes. Compare with the
[historical nested recipe](realdata/NESTED.md) only after verifying the
split procedure, dataset/seed/model keys and matched full scores. The
nested recipe is a separate historical study and does not select any
masks in this experiment. No claims about statistical significance.

## Reproduction

Use the versions recorded in the earlier family study. Run from the
checkout, with a new output directory and the OpenML cache at `$DATA`.
Repeat a stage unchanged to resume completed jobs.

```sh
mkdir -p frozen
git archive 3a5eed94c1d340468cc66f0cd6240c055083e09e featranker pyproject.toml | tar -xf - -C frozen
export PYTHONPATH="$PWD/frozen:$PWD" LOKY_MAX_CPU_COUNT=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python benchmarks/diagnostic_study.py pilot --out diagnostic-results --workers 3 --data-home "$DATA"
python benchmarks/diagnostic_study.py full --out diagnostic-results --workers 3 --data-home "$DATA"
```
