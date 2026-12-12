# Daphnet LR threshold-grid diagnostic: results

> **SUPERSEDED - do not cite.** Comparison with the frozen runner and evaluator (copied 2026-12-12, hashes verified)
> showed the v1 script differed in: event source (candidate labels vs raw annotation onsets), matching rule (any
> anchor in the episode vs episode start in [onset-H, onset]), exposure, LR solver/imputer, calibrator C, negative
> sampling, feature count (121 vs 120; it included observation_missing_pct) and the zero-alarm tie rule.
> Re-run with `scripts/daphnet_lr_exact_threshold_diagnostic_v2_20261212.py`.
Run date: 2026-12-12, server output `outputs/daphnet_lr_exact_threshold_diagnostic_20261212T064011Z/`.
Source: `lr_grid_comparison_summary.csv` as pasted from the server terminal (the file itself is not copied to this machine; per-fold CSV and config.json not yet reviewed).
Script: `scripts/daphnet_lr_exact_threshold_diagnostic_20261212.py`. Sums over 10 held-out subjects. Q = 201-quantile grid, E = every distinct OOF score.

| H | FA cap/h | Inner detected E / Q | Held-out detected E / Q | Held-out false alarms E / Q |
|---|---|---|---|---|
| 1 | 0.5 | 0 / 0 | 0 / 0 | 12 / 11 |
| 1 | 1.0 | 0 / 0 | 0 / 0 | 12 / 11 |
| 1 | 2.0 | 4 / 0 | 0 / 0 | 11 / 11 |
| 2 | 0.5 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2 | 1.0 | 0 / 0 | 0 / 0 | 6 / 6 |
| 2 | 2.0 | 0 / 0 | 0 / 0 | 7 / 6 |
| 3 | 0.5 | 0 / 0 | 0 / 0 | 11 / 11 |
| 3 | 1.0 | 1 / 0 | 0 / 0 | 11 / 11 |
| 3 | 2.0 | 1 / 0 | 0 / 0 | 11 / 11 |

## Reading
- The quantile grid did miss a few feasible inner operating points (H1 cap 2: 4 detections; H3 caps 1 and 2: 1 each).
- None of that transfers: held-out detections are 0 under both grids in every cell. The exact grid adds one false alarm in three cells.
- Within this re-implementation, grid resolution does not explain the weak LR event detection.
- Inner detection counts are summed across outer folds, so the same event can be counted in several folds.

## Limits
- The event evaluator and LR settings were re-implemented without sight of the frozen evaluator or runner. Counts are not comparable with the frozen benchmark, and zero detections everywhere could partly reflect a mismatch. Check against `daphnet_event_evaluation_20261130_084306.py` before citing.
- LR only; the other six models are not covered.
