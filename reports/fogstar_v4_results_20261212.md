# FoG-STAR v4 results (classical models)
Run `outputs/fogstar_v4_fa_capped_20261212T181340/` (config.json holds script and input hashes). Script `scripts/run_fogstar_v4_fa_capped_20261212.py`.
22-fold subject LOSO; LR, HGB, RF only (no XGBoost or deep models).

## Event level (1 FA/h caps shown; 0.5 and 2 are in pooled_summary.csv and are near-identical)
| horizon_s | model | policy | events | detected | fa | sensitivity | fa_per_anchor_h | fa_per_wallclock_h |
|---|---|---|---|---|---|---|---|---|
| 1 | HGB | F1MAX | 89 | 31 | 140 | 0.348 | 138.767 | 91.937 |
| 1 | HGB | FA1.0 | 89 | 1 | 7 | 0.011 | 6.938 | 4.597 |
| 1 | HGB | WALL_FA1.0 | 89 | 1 | 7 | 0.011 | 6.938 | 4.597 |
| 1 | LR | F1MAX | 89 | 27 | 92 | 0.303 | 91.189 | 60.416 |
| 1 | LR | FA1.0 | 89 | 0 | 2 | 0.0 | 1.982 | 1.313 |
| 1 | LR | WALL_FA1.0 | 89 | 0 | 2 | 0.0 | 1.982 | 1.313 |
| 1 | RF | F1MAX | 89 | 23 | 87 | 0.258 | 86.233 | 57.132 |
| 1 | RF | FA1.0 | 89 | 1 | 2 | 0.011 | 1.982 | 1.313 |
| 1 | RF | WALL_FA1.0 | 89 | 1 | 2 | 0.011 | 1.982 | 1.313 |
| 2 | HGB | F1MAX | 91 | 47 | 185 | 0.516 | 183.37 | 121.488 |
| 2 | HGB | FA1.0 | 91 | 0 | 0 | 0.0 | 0.0 | 0.0 |
| 2 | HGB | WALL_FA1.0 | 91 | 0 | 0 | 0.0 | 0.0 | 0.0 |
| 2 | LR | F1MAX | 91 | 47 | 116 | 0.516 | 114.978 | 76.176 |
| 2 | LR | FA1.0 | 91 | 0 | 2 | 0.0 | 1.982 | 1.313 |
| 2 | LR | WALL_FA1.0 | 91 | 0 | 2 | 0.0 | 1.982 | 1.313 |
| 2 | RF | F1MAX | 91 | 50 | 99 | 0.549 | 98.128 | 65.013 |
| 2 | RF | FA1.0 | 91 | 1 | 5 | 0.011 | 4.956 | 3.283 |
| 2 | RF | WALL_FA1.0 | 91 | 1 | 5 | 0.011 | 4.956 | 3.283 |
| 3 | HGB | F1MAX | 92 | 60 | 144 | 0.652 | 142.731 | 94.564 |
| 3 | HGB | FA1.0 | 92 | 0 | 0 | 0.0 | 0.0 | 0.0 |
| 3 | HGB | WALL_FA1.0 | 92 | 0 | 0 | 0.0 | 0.0 | 0.0 |
| 3 | LR | F1MAX | 92 | 44 | 93 | 0.478 | 92.181 | 61.072 |
| 3 | LR | FA1.0 | 92 | 0 | 0 | 0.0 | 0.0 | 0.0 |
| 3 | LR | WALL_FA1.0 | 92 | 0 | 0 | 0.0 | 0.0 | 0.0 |
| 3 | RF | F1MAX | 92 | 63 | 90 | 0.685 | 89.207 | 59.102 |
| 3 | RF | FA1.0 | 92 | 0 | 0 | 0.0 | 0.0 | 0.0 |
| 3 | RF | WALL_FA1.0 | 92 | 0 | 0 | 0.0 | 0.0 | 0.0 |

## Window level (mean over subjects that have positives)
| horizon_s | model | auprc | prev | auroc |
|---|---|---|---|---|
| 1 | HGB | 0.214 | 0.042 | 0.72 |
| 1 | LR | 0.115 | 0.042 | 0.695 |
| 1 | RF | 0.192 | 0.042 | 0.718 |
| 2 | HGB | 0.196 | 0.083 | 0.681 |
| 2 | LR | 0.185 | 0.083 | 0.696 |
| 2 | RF | 0.187 | 0.083 | 0.667 |
| 3 | HGB | 0.27 | 0.125 | 0.653 |
| 3 | LR | 0.213 | 0.125 | 0.661 |
| 3 | RF | 0.239 | 0.125 | 0.653 |

## Reading
- Under FA caps, detections are 0 or 1 of about 90 events for every model and horizon.
- F1-max detects 26-69% of events but at 86-183 false alarms per anchor-hour (57-121 per wall-clock hour).
- Window AUPRC is several times prevalence, so there is window-level signal. It is not usable at the capped operating points.
- The stream is about 1 anchor-hour (1.5 wall-clock hours), so caps of 0.5-2 per hour allow only about one alarm in total: the operating points are barely distinguishable.
- Not comparable with Daphnet figures: different event and matching definitions.
- Not done: chance-alarm baseline, movement-matched check, task-held-out analysis.
