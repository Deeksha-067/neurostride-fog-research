# FoG-STAR v4: chance and movement checks
Script `scripts/fogstar_v4_chance_and_movement_checks_20261212.py` (methods in docstring). N=5000, K=30.

## A. Detections vs chance
| horizon_s | model | policy | observed | chance_mean | chance_q95 | p_value |
|---|---|---|---|---|---|---|
| 1 | HGB | F1MAX | 31 | 11.51 | 16.0 | 0.0002 |
| 1 | HGB | FA1.0 | 1 | 0.24 | 1.0 | 0.2204 |
| 1 | LR | F1MAX | 27 | 21.09 | 25.0 | 0.01 |
| 1 | LR | FA1.0 | 0 | 0.14 | 1.0 | 1.0 |
| 1 | RF | F1MAX | 23 | 10.68 | 15.0 | 0.0002 |
| 1 | RF | FA1.0 | 1 | 0.1 | 1.0 | 0.1036 |
| 2 | HGB | F1MAX | 47 | 33.27 | 38.0 | 0.0004 |
| 2 | HGB | FA1.0 | 0 | 0.0 | 0.0 | 1.0 |
| 2 | LR | F1MAX | 47 | 39.55 | 44.0 | 0.0026 |
| 2 | LR | FA1.0 | 0 | 0.25 | 1.0 | 1.0 |
| 2 | RF | F1MAX | 50 | 37.59 | 43.0 | 0.0002 |
| 2 | RF | FA1.0 | 1 | 0.26 | 1.0 | 0.2555 |
| 3 | HGB | F1MAX | 60 | 49.92 | 55.0 | 0.001 |
| 3 | HGB | FA1.0 | 0 | 0.0 | 0.0 | 1.0 |
| 3 | LR | F1MAX | 44 | 39.08 | 43.0 | 0.0398 |
| 3 | LR | FA1.0 | 0 | 0.0 | 0.0 | 1.0 |
| 3 | RF | F1MAX | 63 | 53.23 | 58.0 | 0.0006 |
| 3 | RF | FA1.0 | 0 | 0.0 | 0.0 | 1.0 |

## B. Pre-event percentile (0.5 = chance)
Median background blocks per subject: 132.

| horizon_s | model | events | subjects | plain | matched | ci_low | ci_high | movement_only |
|---|---|---|---|---|---|---|---|---|
| 1 | HGB | 89 | 15 | 0.707 | 0.687 | 0.622 | 0.757 | 0.622 |
| 1 | LR | 89 | 15 | 0.657 | 0.637 | 0.582 | 0.685 | 0.622 |
| 1 | RF | 89 | 15 | 0.714 | 0.688 | 0.637 | 0.738 | 0.622 |
| 2 | HGB | 91 | 15 | 0.684 | 0.626 | 0.563 | 0.688 | 0.639 |
| 2 | LR | 91 | 15 | 0.662 | 0.601 | 0.55 | 0.663 | 0.639 |
| 2 | RF | 91 | 15 | 0.637 | 0.572 | 0.513 | 0.631 | 0.639 |
| 3 | HGB | 92 | 15 | 0.676 | 0.613 | 0.559 | 0.662 | 0.67 |
| 3 | LR | 92 | 15 | 0.639 | 0.586 | 0.511 | 0.652 | 0.67 |
| 3 | RF | 92 | 15 | 0.608 | 0.543 | 0.484 | 0.601 | 0.67 |

## Reading
- F1-max operating point: detections exceed the circular-shift null in all 9 model-horizon cells nominally; 7 pass Bonferroni over 18 tests (0.0028). LR at H1 (p=0.010) and H3 (p=0.040) do not. The null shifts alarms within the same recording (same task), so task identity alone does not explain the excess. Alarm rates there are about 57-121 per wall-clock hour.
- 1 FA/h cap: no cell differs from chance (0-1 detections).
- Movement: intensity alone ranks pre-event blocks at 0.62-0.67. After matching, model percentiles are 0.54-0.69; 8 of 9 intervals lie above 0.5 (not RF at H3). Uncorrected, 15 subjects.
- So FoG-STAR shows a weak pre-event signal that movement intensity does not fully explain. Turning and gait initiation are not controlled, and the circular-shift null does not control movement within a recording.
