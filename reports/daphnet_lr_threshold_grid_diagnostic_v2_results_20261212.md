# Daphnet LR threshold-grid diagnostic v2: results (verified against frozen code)
Run 2026-12-12, server output `outputs/daphnet_lr_exact_threshold_diagnostic_v2_20261212T102619Z/`.
Script: `scripts/daphnet_lr_exact_threshold_diagnostic_v2_20261212.py` (imports the hash-checked frozen runner and evaluator).
Source: `summary.csv` as pasted from the server terminal; per_fold.csv and config.json not yet reviewed.

**Reproduction:** 90/90 QUANTILE201 thresholds equal the frozen benchmark's saved LogisticRegression thresholds.

| H | FA cap/h | Inner detected E / Q | Held-out detected E / Q | Held-out false alarms (FA/h), both grids |
|---|---|---|---|---|
| 1 | 0.5 | 0 / 0 (of 1773) | 0 / 0 (of 197) | 0 (0.00) |
| 1 | 1.0 | 0 / 0 | 0 / 0 | 11 (2.59) |
| 1 | 2.0 | 0 / 0 | 0 / 0 | 11 (2.59) |
| 2 | 0.5 | 0 / 0 (of 1773) | 0 / 0 (of 197) | 0 (0.00) |
| 2 | 1.0 | 0 / 0 | 0 / 0 | 0 (0.00) |
| 2 | 2.0 | 4 / 0 | 0 / 0 | 6 (1.42) |
| 3 | 0.5 | 0 / 0 (of 1782) | 0 / 0 (of 198) | 0 (0.00) |
| 3 | 1.0 | 0 / 0 | 0 / 0 | 11 (2.60) |
| 3 | 2.0 | 3 / 0 | 0 / 0 | 11 (2.60) |

## Conclusion (LogisticRegression only)
- The exact grid finds a few more inner-data detections at cap 2 (H2: 4, H3: 3). None transfers to held-out subjects; held-out results are identical under both grids.
- The 201-quantile grid is not the cause of LR's zero held-out event detection. The handover's open question is answered for LR; the other six models are untested.
- Where alarms occur at caps 1 and 2, held-out FA/h can exceed the cap (up to 2.6 at cap 1): the inner operating point does not transfer.
- Inner counts are summed over 10 outer folds, so events repeat up to nine times.

## To verify: handover aggregate labels
The handover reports, "at 1 FA/h", H1 9 detections, H2 6, H3 0, with denominators 4137 / 4137 / 4158.
These equal 197x21, 197x21 and 198x21 (7 models x 3 FA targets), so the figures appear to be pooled over all models AND all three targets, not a single 1 FA/h operating point. Check `fold_metrics.csv` before citing.
