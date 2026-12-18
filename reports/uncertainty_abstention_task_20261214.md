# Calibration, abstention and task analysis
Script `scripts/uncertainty_abstention_task_20261214.py` (method in docstring).

## Calibration of the ensemble
| dataset | horizon_s | models | prevalence | brier | brier_of_prevalence | ece | ece_median_subject | ece_worst_subject | mean_p_on_positives |
|---|---|---|---|---|---|---|---|---|---|
| Daphnet | 1 | 7 | 0.0129 | 0.0126 | 0.0127 | 0.001 | 0.0108 | 0.0289 | 0.0248 |
| Daphnet | 2 | 7 | 0.0248 | 0.0237 | 0.0242 | 0.0007 | 0.0156 | 0.0544 | 0.0428 |
| Daphnet | 3 | 7 | 0.0362 | 0.0342 | 0.0349 | 0.0018 | 0.0265 | 0.0798 | 0.0573 |
| FoG-STAR | 1 | 3 | 0.0245 | 0.0235 | 0.0239 | 0.0002 | 0.0199 | 0.0816 | 0.0358 |
| FoG-STAR | 2 | 3 | 0.0487 | 0.0448 | 0.0464 | 0.0052 | 0.0345 | 0.1608 | 0.074 |
| FoG-STAR | 3 | 3 | 0.0727 | 0.0646 | 0.0674 | 0.0169 | 0.0558 | 0.257 | 0.1039 |

## Selective prediction
| dataset | horizon_s | coverage | rule | brier | positives_kept | auprc_over_prevalence |
|---|---|---|---|---|---|---|
| Daphnet | 1 | 0.9 | confidence | 0.0081 | 0.5685 | 2.184 |
| Daphnet | 1 | 0.9 | disagreement | 0.0095 | 0.6751 | 2.5613 |
| Daphnet | 1 | 0.9 | random | 0.0126 | 0.9013 | 2.5609 |
| Daphnet | 1 | 0.8 | confidence | 0.0059 | 0.3706 | 2.9121 |
| Daphnet | 1 | 0.8 | disagreement | 0.0083 | 0.5228 | 3.2814 |
| Daphnet | 1 | 0.8 | random | 0.0126 | 0.7996 | 2.5917 |
| Daphnet | 1 | 0.7 | confidence | 0.0045 | 0.2437 | 2.7269 |
| Daphnet | 1 | 0.7 | disagreement | 0.0072 | 0.3959 | 2.3882 |
| Daphnet | 1 | 0.7 | random | 0.0127 | 0.7026 | 2.5888 |
| Daphnet | 2 | 0.9 | confidence | 0.0156 | 0.5794 | 2.5584 |
| Daphnet | 2 | 0.9 | disagreement | 0.0201 | 0.7619 | 3.3576 |
| Daphnet | 2 | 0.9 | random | 0.0237 | 0.9007 | 2.7142 |
| Daphnet | 2 | 0.8 | confidence | 0.0118 | 0.3862 | 3.4702 |
| Daphnet | 2 | 0.8 | disagreement | 0.0174 | 0.5847 | 4.0916 |
| Daphnet | 2 | 0.8 | random | 0.0237 | 0.8021 | 2.7196 |
| Daphnet | 2 | 0.7 | confidence | 0.009 | 0.2566 | 3.689 |
| Daphnet | 2 | 0.7 | disagreement | 0.0141 | 0.4101 | 3.2657 |
| Daphnet | 2 | 0.7 | random | 0.0237 | 0.6997 | 2.7219 |
| Daphnet | 3 | 0.9 | confidence | 0.024 | 0.6164 | 1.9959 |
| Daphnet | 3 | 0.9 | disagreement | 0.0297 | 0.78 | 2.8553 |
| Daphnet | 3 | 0.9 | random | 0.0341 | 0.8995 | 2.1198 |
| Daphnet | 3 | 0.8 | confidence | 0.0193 | 0.4364 | 2.6758 |
| Daphnet | 3 | 0.8 | disagreement | 0.0267 | 0.62 | 2.7719 |
| Daphnet | 3 | 0.8 | random | 0.0343 | 0.8033 | 2.1235 |
| Daphnet | 3 | 0.7 | confidence | 0.0156 | 0.3091 | 2.623 |
| Daphnet | 3 | 0.7 | disagreement | 0.023 | 0.4618 | 2.4987 |
| Daphnet | 3 | 0.7 | random | 0.0342 | 0.7011 | 2.1335 |
| FoG-STAR | 1 | 0.9 | confidence | 0.0179 | 0.6742 | 1.7939 |
| FoG-STAR | 1 | 0.9 | disagreement | 0.0199 | 0.7528 | 2.0482 |
| FoG-STAR | 1 | 0.9 | random | 0.0236 | 0.9041 | 2.7398 |
| FoG-STAR | 1 | 0.8 | confidence | 0.0168 | 0.5618 | 1.9036 |
| FoG-STAR | 1 | 0.8 | disagreement | 0.0177 | 0.5955 | 2.5636 |
| FoG-STAR | 1 | 0.8 | random | 0.0236 | 0.8044 | 2.7486 |
| FoG-STAR | 1 | 0.7 | confidence | 0.0139 | 0.4045 | 2.1643 |
| FoG-STAR | 1 | 0.7 | disagreement | 0.0168 | 0.4944 | 2.0986 |
| FoG-STAR | 1 | 0.7 | random | 0.0235 | 0.7014 | 2.7993 |
| FoG-STAR | 2 | 0.9 | confidence | 0.0392 | 0.7797 | 2.6413 |
| FoG-STAR | 2 | 0.9 | disagreement | 0.0415 | 0.8362 | 3.2367 |
| FoG-STAR | 2 | 0.9 | random | 0.0448 | 0.9028 | 2.4152 |
| FoG-STAR | 2 | 0.8 | confidence | 0.0357 | 0.6271 | 2.544 |
| FoG-STAR | 2 | 0.8 | disagreement | 0.037 | 0.661 | 3.8233 |
| FoG-STAR | 2 | 0.8 | random | 0.0447 | 0.8 | 2.4251 |
| FoG-STAR | 2 | 0.7 | confidence | 0.0325 | 0.4972 | 2.8509 |
| FoG-STAR | 2 | 0.7 | disagreement | 0.0361 | 0.565 | 3.9083 |
| FoG-STAR | 2 | 0.7 | random | 0.0445 | 0.6973 | 2.4381 |
| FoG-STAR | 3 | 0.9 | confidence | 0.0573 | 0.7879 | 2.215 |
| FoG-STAR | 3 | 0.9 | disagreement | 0.0612 | 0.8561 | 2.5594 |
| FoG-STAR | 3 | 0.9 | random | 0.0647 | 0.9031 | 2.1563 |
| FoG-STAR | 3 | 0.8 | confidence | 0.0515 | 0.6212 | 2.3291 |
| FoG-STAR | 3 | 0.8 | disagreement | 0.0585 | 0.7273 | 2.842 |
| FoG-STAR | 3 | 0.8 | random | 0.0646 | 0.8016 | 2.1527 |
| FoG-STAR | 3 | 0.7 | confidence | 0.0481 | 0.5076 | 2.5381 |
| FoG-STAR | 3 | 0.7 | disagreement | 0.059 | 0.6439 | 2.8837 |
| FoG-STAR | 3 | 0.7 | random | 0.0646 | 0.7017 | 2.1636 |

## FoG-STAR: task identity
| horizon_s | auroc_model | auroc_task_only | auroc_model_within_task |
|---|---|---|---|
| 1 | 0.714 | 0.41 | 0.705 |
| 2 | 0.742 | 0.392 | 0.744 |
| 3 | 0.717 | 0.376 | 0.713 |

| horizon_s | task | windows | positives | auroc_within_task |
|---|---|---|---|---|
| 1 | 1 | 905 | 19 | 0.789 |
| 1 | 2 | 138 | 0 | nan |
| 1 | 3 | 405 | 15 | 0.735 |
| 1 | 4 | 1074 | 26 | 0.777 |
| 1 | 5 | 129 | 2 | 0.654 |
| 1 | 6 | 645 | 16 | 0.593 |
| 1 | 7 | 336 | 11 | 0.52 |
| 2 | 1 | 905 | 38 | 0.836 |
| 2 | 2 | 138 | 0 | nan |
| 2 | 3 | 405 | 31 | 0.816 |
| 2 | 4 | 1074 | 51 | 0.804 |
| 2 | 5 | 129 | 5 | 0.702 |
| 2 | 6 | 645 | 31 | 0.535 |
| 2 | 7 | 336 | 21 | 0.643 |
| 3 | 1 | 905 | 57 | 0.799 |
| 3 | 2 | 138 | 0 | nan |
| 3 | 3 | 405 | 48 | 0.798 |
| 3 | 4 | 1074 | 76 | 0.778 |
| 3 | 5 | 129 | 8 | 0.368 |
| 3 | 6 | 645 | 46 | 0.541 |
| 3 | 7 | 336 | 29 | 0.602 |
