# Daphnet benchmark consolidation (corrected nested LOSO)
Date 2026-12-12. Source: `fold_metrics.csv` of `outputs/daphnet_nested_loso_corrected_20261130T114543Z`
(630 rows), copied read-only from the server. SHA-256 `faf5cd54c045fd9ff183c9d8e6d151ff4a9af8023f6ec96aa32a0eb7ae4a032d`.
Script: `scripts/consolidate_daphnet_fold_metrics_20261212.py`. Full tables: `daphnet_consolidated_per_model_20261212.csv`, `daphnet_consolidated_per_subject_20261212.csv`.

## 1. Correction to the handover
The handover's "at 1 FA/h" figures are sums over **all 7 models and all 3 FA targets** (21 runs per event):

| horizon_s | n_detected_events | n_events | n_false_alarm_episodes | wall_clock_exposure_hours | fa_per_h |
|---|---|---|---|---|---|
| 1 | 9 | 4137 | 172 | 89.098 | 1.93 |
| 2 | 6 | 4137 | 51 | 88.9 | 0.574 |
| 3 | 0 | 4158 | 37 | 88.702 | 0.417 |

The 1 FA/h target alone (still summed over 7 models):

| horizon_s | n_detected_events | n_events | n_false_alarm_episodes | wall_clock_exposure_hours | fa_per_h |
|---|---|---|---|---|---|
| 1 | 3 | 1379 | 61 | 29.699 | 2.054 |
| 2 | 2 | 1379 | 15 | 29.633 | 0.506 |
| 3 | 0 | 1386 | 16 | 29.567 | 0.541 |

Do not cite the pooled figures as an operating point. No single system achieved them.

## 2. Per model at the 1 FA/h target
AUPRC is the mean over subjects with events; compare it with mean_prevalence (chance level).

| horizon_s | model | events | detected | sensitivity | false_alarms | fa_per_h | subjects_over_cap | max_subject_fa_per_h | subjects_with_detection | median_lead_s | mean_auprc | mean_prevalence | mean_brier | mean_ece |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1D_CNN | 197 | 0 | 0.0 | 4 | 0.943 | 1 | 6.481 | 0 | nan | 0.105 | 0.019 | 0.016 | 0.013 |
| 1 | CNN_LSTM | 197 | 0 | 0.0 | 0 | 0.0 | 0 | 0.0 | 0 | nan | 0.109 | 0.019 | 0.015 | 0.011 |
| 1 | HistGradientBoosting | 197 | 0 | 0.0 | 4 | 0.943 | 1 | 9.149 | 0 | nan | 0.088 | 0.019 | 0.015 | 0.011 |
| 1 | LSTM | 197 | 1 | 0.005 | 16 | 3.771 | 1 | 40.967 | 1 | 0.594 | 0.035 | 0.019 | 0.015 | 0.01 |
| 1 | LogisticRegression | 197 | 0 | 0.0 | 11 | 2.593 | 1 | 21.903 | 0 | nan | 0.089 | 0.019 | 0.016 | 0.01 |
| 1 | RandomForest | 197 | 2 | 0.01 | 22 | 5.185 | 2 | 49.724 | 1 | 0.398 | 0.116 | 0.019 | 0.015 | 0.011 |
| 1 | XGBoost | 197 | 0 | 0.0 | 4 | 0.943 | 1 | 9.149 | 0 | nan | 0.102 | 0.019 | 0.015 | 0.01 |
| 2 | 1D_CNN | 197 | 0 | 0.0 | 4 | 0.945 | 1 | 6.486 | 0 | nan | 0.182 | 0.037 | 0.029 | 0.022 |
| 2 | CNN_LSTM | 197 | 0 | 0.0 | 3 | 0.709 | 2 | 3.993 | 0 | nan | 0.15 | 0.037 | 0.029 | 0.021 |
| 2 | HistGradientBoosting | 197 | 2 | 0.01 | 4 | 0.945 | 1 | 9.172 | 1 | 0.696 | 0.135 | 0.037 | 0.028 | 0.016 |
| 2 | LSTM | 197 | 0 | 0.0 | 0 | 0.0 | 0 | 0.0 | 0 | nan | 0.065 | 0.037 | 0.029 | 0.02 |
| 2 | LogisticRegression | 197 | 0 | 0.0 | 0 | 0.0 | 0 | 0.0 | 0 | nan | 0.146 | 0.037 | 0.029 | 0.025 |
| 2 | RandomForest | 197 | 0 | 0.0 | 0 | 0.0 | 0 | 0.0 | 0 | nan | 0.147 | 0.037 | 0.028 | 0.019 |
| 2 | XGBoost | 197 | 0 | 0.0 | 4 | 0.945 | 1 | 9.172 | 0 | nan | 0.133 | 0.037 | 0.028 | 0.017 |
| 3 | 1D_CNN | 198 | 0 | 0.0 | 1 | 0.237 | 1 | 1.623 | 0 | nan | 0.187 | 0.054 | 0.043 | 0.032 |
| 3 | CNN_LSTM | 198 | 0 | 0.0 | 1 | 0.237 | 1 | 2.002 | 0 | nan | 0.174 | 0.054 | 0.041 | 0.027 |
| 3 | HistGradientBoosting | 198 | 0 | 0.0 | 0 | 0.0 | 0 | 0.0 | 0 | nan | 0.161 | 0.054 | 0.041 | 0.027 |
| 3 | LSTM | 198 | 0 | 0.0 | 0 | 0.0 | 0 | 0.0 | 0 | nan | 0.095 | 0.054 | 0.042 | 0.028 |
| 3 | LogisticRegression | 198 | 0 | 0.0 | 11 | 2.604 | 1 | 22.024 | 0 | nan | 0.156 | 0.054 | 0.042 | 0.032 |
| 3 | RandomForest | 198 | 0 | 0.0 | 3 | 0.71 | 2 | 6.245 | 0 | nan | 0.169 | 0.054 | 0.041 | 0.029 |
| 3 | XGBoost | 198 | 0 | 0.0 | 0 | 0.0 | 0 | 0.0 | 0 | nan | 0.16 | 0.054 | 0.041 | 0.027 |

All three targets are in the per-model CSV.

## 3. Subjects
Eligible events per subject (single model):

| heldout_subject | 1 | 2 | 3 |
|---|---|---|---|
| S01 | 21 | 21 | 21 |
| S02 | 18 | 18 | 18 |
| S03 | 34 | 34 | 34 |
| S04 | 0 | 0 | 0 |
| S05 | 51 | 51 | 52 |
| S06 | 10 | 10 | 10 |
| S07 | 22 | 22 | 22 |
| S08 | 14 | 14 | 14 |
| S09 | 27 | 27 | 27 |
| S10 | 0 | 0 | 0 |

Detections at 1 FA/h, summed over 7 models:

| heldout_subject | 1 | 2 | 3 |
|---|---|---|---|
| S01 | 0 | 0 | 0 |
| S02 | 0 | 0 | 0 |
| S03 | 0 | 2 | 0 |
| S04 | 0 | 0 | 0 |
| S05 | 1 | 0 | 0 |
| S06 | 0 | 0 | 0 |
| S07 | 2 | 0 | 0 |
| S08 | 0 | 0 | 0 |
| S09 | 0 | 0 | 0 |
| S10 | 0 | 0 | 0 |

S04 and S10 have no eligible events, so they contribute false alarms and exposure only.

## Limits
- Detections are very few; model ranking on sensitivity is not meaningful at these counts.
- Whether any detection count exceeds a chance-alarm baseline has not been tested.
- Brier and ECE are dominated by the majority negative class.
