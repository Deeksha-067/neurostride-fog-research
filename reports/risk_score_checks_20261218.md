# Stricter checks on the risk-score result

Script `scripts/risk_score_checks_20261218.py`; rules fixed in its docstring.

## A. Model minus movement, exact sign-flip test, Holm across the six cells (99.17% intervals)
| dataset | W | subjects | diff | ci_99_17 | p_exact | p_holm |
|---|---|---|---|---|---|---|
| Daphnet | 10 | 8 | 0.162 | [+0.088, +0.257] | 0.0078 | 0.0469 |
| Daphnet | 20 | 8 | 0.152 | [+0.053, +0.258] | 0.0156 | 0.0781 |
| Daphnet | 30 | 8 | 0.13 | [+0.000, +0.262] | 0.0469 | 0.1875 |
| FoG-STAR | 10 | 15 | 0.069 | [-0.050, +0.168] | 0.145 | 0.4349 |
| FoG-STAR | 20 | 14 | 0.031 | [-0.126, +0.170] | 0.6095 | 0.6095 |
| FoG-STAR | 30 | 11 | -0.096 | [-0.274, +0.035] | 0.1943 | 0.4349 |

## B. Block-shift null for alarm-level sensitivity at 10 false alarms per hour
| dataset | W | real_sens_10_per_h | null_95th_pct | null_mean | p |
|---|---|---|---|---|---|
| Daphnet | 10 | 0.174 | 0.045 | 0.024 | 0.005 |
| Daphnet | 20 | 0.171 | 0.064 | 0.039 | 0.005 |
| Daphnet | 30 | 0.178 | 0.072 | 0.046 | 0.005 |

## C. Two other seeds and the trunk-feature LR rival (Daphnet)
| seed | W | AUPRC_model | AUPRC_movement | AUPRC_trunk_lr | model_minus_movement | model_minus_trunk_lr |
|---|---|---|---|---|---|---|
| 1 | 10 | 0.403 | 0.248 | 0.283 | +0.155 [+0.094, +0.230] | +0.121 [+0.049, +0.210] |
| 1 | 20 | 0.495 | 0.345 | 0.398 | +0.150 [+0.074, +0.239] | +0.097 [+0.010, +0.192] |
| 1 | 30 | 0.542 | 0.406 | 0.467 | +0.136 [+0.036, +0.241] | +0.075 [-0.015, +0.179] |
| 2 | 10 | 0.407 | 0.248 | 0.285 | +0.159 [+0.099, +0.228] | +0.122 [+0.042, +0.209] |
| 2 | 20 | 0.497 | 0.345 | 0.398 | +0.152 [+0.076, +0.239] | +0.099 [+0.010, +0.200] |
| 2 | 30 | 0.539 | 0.406 | 0.466 | +0.133 [+0.037, +0.236] | +0.073 [-0.014, +0.174] |
## Verdict under the rules fixed beforehand: NOT CONFIRMED
- (1) Holm-adjusted p < 0.05 in at least 2 of 3 Daphnet cells: FAILED (W = 10: 0.047; W = 20: 0.078; W = 30: 0.19). With 8 participants the smallest possible exact p is 0.0078, so after Holm over six cells only a clean sweep at W = 10 could pass; the rule was demanding for this sample size.
- (2) Alarm-level null p < 0.05 at 10 false alarms per hour: MET in all three cells (p = 0.005, the minimum possible with 200 shifts; real 17-18% against a null 95th percentile of 4-7%).
- (3) Same sign in every cell for both extra seeds: MET (differences +0.13 to +0.16, nearly identical across seeds).
- (4) Beats the trunk-feature logistic regression in at least 2 of 3 cells: MET (W = 10 and 20; W = 30 interval includes zero).
- The evidence points the same way across seeds, a fairer chance test and a tougher rival, but the number of Daphnet participants is too small to establish it statistically. It cannot be called confirmed, and FoG-STAR did not show it.
