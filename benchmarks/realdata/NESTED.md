# Paired subset validation protocol

Fixed 2026-12-12 before the first pilot. This is a descriptive follow-up to
[the original protocol](PREREG.md) using the same datasets and outer splits.
The [audit rerun](../results/realdata/realdata-20261212-audit.json) supplies
four archived comparators. Their scores were already known when we chose
the pilot. This study cannot establish performance on unseen datasets.

## Decision and evaluation

1. Use the existing OpenML IDs, target encoding, stratified classification
   or unstratified regression 70/30 splits and seeds 0, 1 and 2. Use balanced
   accuracy or R² respectively. Treat columns as singleton groups.
2. Split only the outer training rows into three shuffled validation folds
   with the same seed, stratified for classification. For each training
   partition fit the archived fast selector with five splits, five repeats,
   no shadows, median imputation and both sampling limits at 5,000. Reuse
   the split reports. Recompute the stability order for every candidate
   because the top-k share breaks ties.
3. Test 1, 2, 3, 5 and the ceilings of 25%, 50% and 75% of the width.
   Deduplicate and exclude sizes that would retain all columns. For each
   candidate and the all-feature comparator fit the archived linear,
   200-tree random forest and histogram gradient boosting pipelines on
   identical training rows. Fit preprocessing separately in each pipeline.
4. For each model choose the smallest candidate whose three paired score
   differences average at least −0.01, using the example's rounding allowance.
   Missing scores disqualify that candidate. If none qualifies keep all
   columns. Record failures separately from a complete grid with no winner.
5. Freeze every choice before scoring on the outer test rows. Refit the
   selector on all outer training rows if needed. Evaluate the chosen
   pipeline and the full pipeline once each. Reuse the full score on
   fallback. An unsuccessful final refit leaves a missing outcome.

## Expansion and reporting

Test row isolation, agreement with independent selector fits including ties,
determinism, failures and restart handling first. Run letter, ozone-level-8hr,
us_crime and elevators as a pilot. Require all 36 pairs, the correct shapes,
complete inner grids and finite outer scores matching the archived full
comparators within 1e-9. Preserve the pilot evidence before starting the
remaining nine datasets. Any resolved implementation or protocol change
requires a fresh pilot. No score advantage is required.

Retain all 117 dataset/seed/model combinations, actual column counts, selected
sizes, validation differences, paired scores, failures, elapsed seconds and
fallback counts. Compare against each archived method by dataset and model,
averaging only complete three-seed sets. Use the original ±0.01 bands and
report missing pairs. No significance tests or universal tolerance claims.

## Reproduction

Use the dependency versions in the audit rerun and a separate results directory.
The commands below run from the source checkout. Set native thread limits to
one for reproducible timing conditions. Reduce workers on smaller machines.

```bash
export LOKY_MAX_CPU_COUNT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q benchmarks/realdata/test_nested.py tests/test_compare_subsets.py
python -m benchmarks.realdata.nested pilot --out ./nested-results --workers 6
python -m benchmarks.realdata.nested expand --out ./nested-results --workers 6
```

Use the same optional `--data-home` for an existing OpenML cache. Rerun
the same command to resume. Only completed dataset/seed units are reused.
