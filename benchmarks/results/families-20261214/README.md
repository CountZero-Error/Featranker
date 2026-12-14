# When model families disagree

[Study design](../../FAMILIES.md) · [English results](../../../docs/calibration.md) · [简体中文](../../../docs/zh-CN/calibration.md) · [Real data](../../../docs/realdata.md) · [真实数据](../../../docs/zh-CN/realdata.md)

## Decision

The predeclared checks passed. A resampled summary can flag disagreement for review on independent data. The flag has no effect on selection. This experiment cannot establish interactions, control false discoveries or predict how a new dataset will respond.

| Check | Required | Observed |
|---|---:|---:|
| Both product columns recovered, binary classification with fast models and joint shadows | ≥27 of 30 | 28 of 30 |
| Pure-noise groups selected in the matched control | ≤15 of 300 | 0 of 300 |
| Median extra rule time divided by ranking time | ≤10% | 0.0000268% |
| Extra fits and predictions | 0 | 0 |

The primary rule requires support above 0.5 from at least two model families. The overall share rule recovered the pair in 0 of 30 primary runs. On the same 30 rankings the two-family rule added 63 groups, including 58 individual interaction columns, 3 other signals and 2 neutral copies. It also added groups with an additive target and sometimes missed signals when a correlated proxy was present.

None of the 30 primary null runs selected a group. In a separate null configuration with independent shadows and fast classification, the same family rule selected 3 of 300 groups across 2 runs. The other 6 null configurations selected none under that rule.

Taking the union of the two selection rules changed 32 of 39 real training subsets. Within each dataset and model, we averaged the three paired test differences. The union beat the overall rule by more than 0.01 in 17 pairs, stayed within ±0.01 in 21, and lost more than 0.01 in 1. Compared with all features, the union was within the band in 26 pairs and below it in 13. In this sample the two-family selection equalled the union on every split. The data and split identities were known from earlier work.

The real-data study compared the rules directly. Its saved columns and scores do not establish whether the diagnostic would have enough evidence to flag each addition. The [worked example](../../../examples/compare_family_groups.py) uses the live finding.

## Evidence

- [Replay](replay.json) contains 240 frozen-release runs. All 1,200 selection sets matched the [archive](../20261120-calibration.json). There were 733 splits with no consensus, including 10 runs with no consensus on any split.
- [Fresh synthetic data results](synthetic.json) contain 1,440 runs across 48 configurations. All 1,103 splits with no consensus count as misses. All 17 entirely empty runs count as empty selections. No model or ranking failed and every baseline gate was active.
- [Real-data results](real.json) contain 39 split records, starting with the unchanged 12 pilot records. All 468 scores are present. No dummy fallback was needed. Both the all-column and overall-share baselines matched the [audit](../realdata/realdata-20261212-audit.json) within 1e-9, including matching column counts.
- [Summary](summary.json) gives per-configuration counts, real-data paired differences, and timing samples. Each synthetic rule's `both` counts runs selecting both c and d. Divide each `by_role` count by the number of successful runs for individual recall. Missing role counts are zero. Divide `noise` by `noise_inputs` for group selection rates and `runs_with_noise` by successful runs for run-level rates. `added` is the two-family selection minus the overall selection. A report finding also requires reliable evidence.

## Recheck with 2.2.0

The [new timing](verification-2.2.0.json) includes checking the shares against individual split records. The updated rule recovered all 63 expected flags on the 30 retained primary snapshots. Its median cost was 43.7 microseconds per report and the median ratio to ranking time was 0.00018%. The original timing in [summary.json](summary.json) measures the earlier implementation at `e8226c9`.

To recompute the decisions and time the current check using only saved evidence, run these commands at the checkout root.

```bash
python -m pytest -q benchmarks/test_family_study.py tests/test_family_evidence.py
PYTHONPATH="$PWD:$PWD/benchmarks" python - <<'PY'
import json
from pathlib import Path
from family_results import measure

path = Path("benchmarks/results/families-20261214/synthetic.json")
result = measure(json.loads(path.read_text())["runs"])
print(f"[*] Median extra cost {result['median_fraction']:.6%}")
PY
```

## Reproduction

Use the commands in [FAMILIES.md](../../FAMILIES.md) at the research revision. The reference package is commit `f5f4cdc309cc1631fafe5f9bbcd783e25abfcb38`. The benchmark drivers and protocol are recorded in `594e8a50e5b4c10ab3855dd02d79fca2e100c75e`. The raw files include environment versions and SHA-256 hashes. This run used Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.5.1, pandas 2.2.2, joblib 1.4.2, CatBoost 1.2.8 and XGBoost 3.1.3. Real-data runs used a local OpenML cache via `--data-home`.

After the four stages, use the research checkout for the summary rule. Give the collector a new output directory. It checks pilot identity, the run grids, all archived selections and the exact groups flagged on each saved primary report.

```bash
PYTHONPATH="$PWD" python benchmarks/family_results.py family-results family-evidence
python -m pytest -q benchmarks/test_family_study.py benchmarks/realdata/test_family_holdouts.py tests/test_family_disagreement.py
```

The 30 primary snapshots preserve split baselines, consensus and stability. The timer reads the split count from `shadow_test.n_trials`, the same denominator used by the ranker. It measures five batches of 1,000 calls per snapshot without model objects. We divide each report's median call time by its original ranking time, then take the median of these ratios. Median rule time was 6.5 microseconds. Ranking ran under parallel load. Timings depend on hardware and system load.
