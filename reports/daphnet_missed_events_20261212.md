# Daphnet missed-event analysis (frozen benchmark, descriptive)
Script `scripts/daphnet_missed_event_analysis_20261212.py`. Definitions and the ORACLE caveat are in its docstring.

## 1. Does the score rise before events? (percentile 0.5 = no better than ordinary walking)
| horizon_s | model | events | median_percentile | share_above_90th | share_reaching_threshold |
|---|---|---|---|---|---|
| 1 | 1D_CNN | 197 | 0.856 | 0.437 | 0.0 |
| 1 | CNN_LSTM | 197 | 0.787 | 0.289 | 0.0 |
| 1 | HistGradientBoosting | 197 | 0.817 | 0.289 | 0.005 |
| 1 | LSTM | 197 | 0.549 | 0.112 | 0.005 |
| 1 | LogisticRegression | 197 | 0.784 | 0.325 | 0.0 |
| 1 | RandomForest | 197 | 0.854 | 0.371 | 0.015 |
| 1 | XGBoost | 197 | 0.842 | 0.345 | 0.005 |
| 2 | 1D_CNN | 197 | 0.914 | 0.543 | 0.0 |
| 2 | CNN_LSTM | 197 | 0.847 | 0.401 | 0.0 |
| 2 | HistGradientBoosting | 197 | 0.827 | 0.36 | 0.01 |
| 2 | LSTM | 197 | 0.721 | 0.162 | 0.0 |
| 2 | LogisticRegression | 197 | 0.807 | 0.376 | 0.0 |
| 2 | RandomForest | 197 | 0.888 | 0.462 | 0.0 |
| 2 | XGBoost | 197 | 0.839 | 0.36 | 0.01 |
| 3 | 1D_CNN | 198 | 0.859 | 0.414 | 0.0 |
| 3 | CNN_LSTM | 198 | 0.88 | 0.46 | 0.0 |
| 3 | HistGradientBoosting | 198 | 0.818 | 0.389 | 0.0 |
| 3 | LSTM | 198 | 0.714 | 0.172 | 0.0 |
| 3 | LogisticRegression | 198 | 0.783 | 0.308 | 0.0 |
| 3 | RandomForest | 198 | 0.833 | 0.414 | 0.0 |
| 3 | XGBoost | 198 | 0.814 | 0.348 | 0.0 |

## 2. Actual detections vs ORACLE threshold (uses test labels; upper bound only, 1 FA/h per subject)
| horizon_s | model | events | actual_detected | oracle_detected |
|---|---|---|---|---|
| 1 | 1D_CNN | 197 | 0 | 0 |
| 1 | CNN_LSTM | 197 | 0 | 5 |
| 1 | HistGradientBoosting | 197 | 0 | 3 |
| 1 | LSTM | 197 | 1 | 0 |
| 1 | LogisticRegression | 197 | 0 | 1 |
| 1 | RandomForest | 197 | 2 | 5 |
| 1 | XGBoost | 197 | 0 | 1 |
| 2 | 1D_CNN | 197 | 0 | 2 |
| 2 | CNN_LSTM | 197 | 0 | 4 |
| 2 | HistGradientBoosting | 197 | 2 | 2 |
| 2 | LSTM | 197 | 0 | 0 |
| 2 | LogisticRegression | 197 | 0 | 4 |
| 2 | RandomForest | 197 | 0 | 1 |
| 2 | XGBoost | 197 | 0 | 1 |
| 3 | 1D_CNN | 198 | 0 | 4 |
| 3 | CNN_LSTM | 198 | 0 | 4 |
| 3 | HistGradientBoosting | 198 | 0 | 0 |
| 3 | LSTM | 198 | 0 | 1 |
| 3 | LogisticRegression | 198 | 0 | 1 |
| 3 | RandomForest | 198 | 0 | 0 |
| 3 | XGBoost | 198 | 0 | 0 |

## 3. Median event percentile by subject (mean over 7 models first)
| subject | 1 | 2 | 3 |
|---|---|---|---|
| S01 | 0.591 | 0.642 | 0.615 |
| S02 | 0.744 | 0.787 | 0.827 |
| S03 | 0.865 | 0.875 | 0.888 |
| S05 | 0.786 | 0.795 | 0.77 |
| S06 | 0.607 | 0.61 | 0.575 |
| S07 | 0.731 | 0.722 | 0.754 |
| S08 | 0.598 | 0.691 | 0.705 |
| S09 | 0.892 | 0.899 | 0.887 |

## 4. By time since the previous episode
| horizon_s | since_prev | size | median |
|---|---|---|---|
| 1 | <=5 s | 19 | 0.822 |
| 1 | 5-15 s | 80 | 0.795 |
| 1 | 15-60 s | 54 | 0.734 |
| 1 | >60 s or first | 44 | 0.742 |
| 2 | <=5 s | 19 | 0.779 |
| 2 | 5-15 s | 80 | 0.826 |
| 2 | 15-60 s | 54 | 0.798 |
| 2 | >60 s or first | 44 | 0.791 |
| 3 | <=5 s | 20 | 0.769 |
| 3 | 5-15 s | 80 | 0.824 |
| 3 | 15-60 s | 54 | 0.769 |
| 3 | >60 s or first | 44 | 0.789 |

## 5. False alarms at the 1 FA/h target (all models summed)
| horizon_s | <=10 s after an onset | <=10 s before an onset | further from onsets |
|---|---|---|---|
| 1 | 3 | 17 | 41 |
| 2 | 0 | 5 | 10 |
| 3 | 0 | 1 | 15 |

Recordings with most false alarms:
| recording | false_alarms |
|---|---|
| S06R01 | 25 |
| S07R01 | 19 |
| S03R02 | 12 |
| S05R02 | 9 |
| S10R01 | 9 |
| S05R01 | 8 |

## Limits
Descriptive; no significance tests. Events within a subject are correlated, and the 7 models score the same events.
The 10 s false-alarm bands are not compared with how often a random time falls in them.

## Reading
- There is a pre-event signal: for all models except LSTM the median event scores above about 78% of the same subject's background blocks (chance 50%).
- It is far too weak for the operating point. Under 2% of events reach the benchmark's threshold in any model, and even the label-peeking ORACLE detects at most 5 of 197. Threshold transfer is therefore not the main limit.
- The 1 FA/h limit is strict for recordings this short: about 4.2 h over 10 subjects, so a per-subject cap often allows no false alarm at all (this applies to the ORACLE).
- Possible confound, untested: background includes standing and rest, while FoG occurs during movement. The rise may partly reflect walking or turning rather than pre-FoG change. This is the next check.
