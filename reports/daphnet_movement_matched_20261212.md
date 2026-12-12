# Daphnet: pre-event score rise after matching movement intensity
Script `scripts/daphnet_movement_matched_check_20261212.py` (definitions in docstring). K=200. Values are mean percentiles.

| horizon_s | model | events | plain | matched | ci_low | ci_high | movement_only |
|---|---|---|---|---|---|---|---|
| 1 | 1D_CNN | 197 | 0.79 | 0.724 | 0.647 | 0.803 | 0.727 |
| 1 | CNN_LSTM | 197 | 0.73 | 0.605 | 0.526 | 0.682 | 0.727 |
| 1 | HistGradientBoosting | 197 | 0.74 | 0.594 | 0.478 | 0.665 | 0.727 |
| 1 | LSTM | 197 | 0.572 | 0.449 | 0.368 | 0.548 | 0.727 |
| 1 | LogisticRegression | 197 | 0.759 | 0.633 | 0.513 | 0.727 | 0.727 |
| 1 | RandomForest | 197 | 0.778 | 0.65 | 0.536 | 0.725 | 0.727 |
| 1 | XGBoost | 197 | 0.76 | 0.635 | 0.535 | 0.705 | 0.727 |
| 2 | 1D_CNN | 197 | 0.83 | 0.75 | 0.657 | 0.821 | 0.729 |
| 2 | CNN_LSTM | 197 | 0.782 | 0.673 | 0.585 | 0.771 | 0.729 |
| 2 | HistGradientBoosting | 197 | 0.778 | 0.64 | 0.561 | 0.735 | 0.729 |
| 2 | LSTM | 197 | 0.662 | 0.543 | 0.464 | 0.629 | 0.729 |
| 2 | LogisticRegression | 197 | 0.778 | 0.624 | 0.478 | 0.741 | 0.729 |
| 2 | RandomForest | 197 | 0.782 | 0.657 | 0.543 | 0.741 | 0.729 |
| 2 | XGBoost | 197 | 0.776 | 0.642 | 0.566 | 0.73 | 0.729 |
| 3 | 1D_CNN | 198 | 0.783 | 0.693 | 0.596 | 0.788 | 0.736 |
| 3 | CNN_LSTM | 198 | 0.809 | 0.695 | 0.626 | 0.764 | 0.736 |
| 3 | HistGradientBoosting | 198 | 0.753 | 0.598 | 0.506 | 0.695 | 0.736 |
| 3 | LSTM | 198 | 0.677 | 0.542 | 0.459 | 0.646 | 0.736 |
| 3 | LogisticRegression | 198 | 0.755 | 0.603 | 0.46 | 0.735 | 0.736 |
| 3 | RandomForest | 198 | 0.777 | 0.625 | 0.505 | 0.727 | 0.736 |
| 3 | XGBoost | 198 | 0.751 | 0.582 | 0.474 | 0.695 | 0.736 |

## Reading
- Movement intensity alone ranks pre-event blocks at about 0.73, close to the models' unmatched values (LSTM lower). A large part of the apparent pre-event rise is explained by movement.
- After matching, the rise shrinks but does not vanish: most mean percentiles are about 0.60-0.75. 1D_CNN (0.69-0.75) and CNN_LSTM (0.61-0.70) have 95% intervals above 0.5 at all three horizons.
- This supports a weak pre-event pattern beyond movement intensity. It does not establish it: 21 cells without multiplicity correction, intervals from only 8 subjects, and intensity does not control activity type (turning and gait initiation are known FoG triggers and may explain the remainder).
- Matching may also remove genuine pre-FoG change that shows up as intensity (for example trembling).
- Percentiles of this size remain far below what a 1 FA/h alarm needs.
