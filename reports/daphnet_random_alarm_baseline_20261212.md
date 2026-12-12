# Daphnet: detections versus randomly timed alarms (1 FA/h target)
Script `scripts/daphnet_random_alarm_baseline_20261212.py`; table `daphnet_random_alarm_baseline_20261212.csv`.
20,000 simulations per cell, seed 20261212. Each recording receives the benchmark's own number of alarm episodes at
uniformly random candidate anchors; the frozen matching rule counts detections. Eligible event counts, exposure and
alarm counts were asserted equal to fold_metrics.csv for every subject and model.

| Cell | Alarms | Detected | Random mean | p (one-sided) |
|---|---|---|---|---|
| H1 RandomForest | 24 | 2 | 0.36 | 0.047 |
| H2 HistGradientBoosting | 6 | 2 | 0.26 | 0.027 |
| H1 LSTM | 17 | 1 | 0.61 | 0.46 |
| other 18 cells | 0-11 | 0 | 0-0.20 | 1.0 |

## Reading
- 21 cells were tested. Neither nominal p < 0.05 result survives Bonferroni correction (0.05 / 21 = 0.0024).
- The benchmark therefore gives no reliable evidence of anticipatory event detection above chance at 1 FA/h.
- It is not evidence of no signal: window-level AUPRC exceeds prevalence, and with so few detections the test has little power.

## Limits
- Random alarms are uniform over anchors and do not mimic time-of-walking or clustering; alarms concentrated in walking
  periods would be a stronger null and could raise the random detection rate.
- Alarm counts are taken per recording from the benchmark itself (the comparison is conditional on them).
