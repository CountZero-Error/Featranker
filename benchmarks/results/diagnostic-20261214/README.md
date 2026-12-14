# Final validation of the family disagreement finding

[Protocol](../../DIAGNOSTIC.md) · [English guide](../../../docs/realdata.md) · [简体中文](../../../docs/zh-CN/realdata.md) · [Paired results](summary.json) · [Saved evidence](full.json)

## What the finding adds

We tested the groups named by the public `Report.summary()` in FeatRanker 2.2.0. On 32 of 39 training partitions it flagged at least one group. Adding those groups to the 0.5 share selection restored 194 columns across the study. Average retention rose from 40.20% to 53.02% of the original columns, giving equal weight to each partition. On the other 7 partitions the finding flagged nothing. Every split voted. No candidate was withheld, no mask was empty and no fit failed.

For each dataset and model we averaged the three paired differences on held-out rows. Classification used balanced accuracy and regression used R². Each row below accounts for 39 such averages. The band includes both endpoints.

| Difference | Above +0.01 | Within ±0.01 | Below −0.01 |
|---|---:|---:|---:|
| Share plus flagged groups minus share alone | 17 | 21 | 1 |
| Share plus flagged groups minus all columns | 0 | 26 | 13 |
| Share alone minus all columns | 0 | 20 | 19 |
| Share plus flagged groups minus historical nested choice | 1 | 28 | 10 |

On `kc1`, adding the groups changed the linear model's score by −0.0108 and histogram boosting's by +0.0258. On `ozone-level-8hr`, adding them helped the linear model by +0.0199 but still left a gap of −0.1155 against all columns. Include the full model in validation and test the subset with the model you plan to use.

These are familiar datasets and splits. The live finding produced exactly the same 39 masks as the [historical union of rules](../families-20261214/README.md) here. That agreement depends on evidence quality. Missing votes or inconsistent evidence can suppress a finding on other data. A flag does not establish an interaction or statistical significance. The [nested comparison](../../realdata/NESTED.md) uses archived outcomes, checked against the same split procedure and matching full scores.

## Reproduce or review

The first 12 records in [full.json](full.json) preserve the four-dataset pilot. All 36 pilot comparisons passed before expansion. The full archive contains 39 rankings, 117 matched model comparisons and 351 scores. The maximum absolute discrepancy across 234 archived full and share scores was below 1e-9. Median ranking time was 52.5 seconds and the median time including scoring was 58.1 seconds per dataset and seed on this machine.

- [splits.json](splits.json) records dataset and held-out row fingerprints. Each dataset digest covers the row-major little-endian float64 matrix followed by the JSON column names and labels. Split digests cover ordered little-endian int64 test indices for seeds 0, 1 and 2.
- [full.json](full.json) records package and input hashes, software versions, masks, flags, compact split evidence, scores, errors and timing. It contains no input samples. The compact evidence supports replay of this finding only.
- [summary.json](summary.json) gives retained widths, paired differences, counts and the pilot digest. Its pilot digest covers the first 12 records serialized with Python's `json.dumps(pilot, sort_keys=True)` in UTF-8.

From the repository root, use the frozen source and environment in the [protocol](../../DIAGNOSTIC.md). To verify the committed results without downloading data or fitting models, use the following command.

```sh
python benchmarks/diagnostic_results.py benchmarks/results/diagnostic-20261214 --check
```

After running both protocol stages in a new directory, generate its summary with `python benchmarks/diagnostic_results.py diagnostic-results`. The offline regression test also checks the committed findings against the current package with `python -m pytest -q benchmarks/test_diagnostic_study.py`. New runs will have different timings.
