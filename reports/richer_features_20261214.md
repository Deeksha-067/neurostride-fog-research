# Richer gait features vs current models
Script `scripts/richer_features_model_20261214.py` (plan fixed in docstring).

## Window level (per participant; intervals are for new - old)
| dataset | horizon_s | subjects | auprc_old | auprc_new | auprc_ci_low | auprc_ci_high | auroc_old | auroc_new | auroc_ci_low | auroc_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|
| Daphnet | 1 | 8 | 0.114 | 0.108 | -0.059 | 0.034 | 0.773 | 0.827 | 0.007 | 0.11 |
| Daphnet | 2 | 8 | 0.165 | 0.156 | -0.055 | 0.034 | 0.791 | 0.804 | -0.03 | 0.055 |
| Daphnet | 3 | 8 | 0.187 | 0.209 | -0.032 | 0.069 | 0.759 | 0.8 | -0.013 | 0.098 |
| FoG-STAR | 1 | 15 | 0.182 | 0.145 | -0.132 | 0.061 | 0.745 | 0.635 | -0.202 | -0.013 |
| FoG-STAR | 2 | 15 | 0.213 | 0.186 | -0.071 | 0.017 | 0.718 | 0.669 | -0.099 | 0.001 |
| FoG-STAR | 3 | 15 | 0.297 | 0.218 | -0.151 | -0.013 | 0.686 | 0.644 | -0.088 | 0.005 |

## Event sensitivity
| dataset | horizon_s | fa_per_h | old | new |
|---|---|---|---|---|
| Daphnet | 1 | 5 | 0.005 | 0.015 |
| Daphnet | 1 | 10 | 0.015 | 0.015 |
| Daphnet | 1 | 30 | 0.015 | 0.046 |
| Daphnet | 2 | 5 | 0.01 | 0.005 |
| Daphnet | 2 | 10 | 0.02 | 0.03 |
| Daphnet | 2 | 30 | 0.066 | 0.066 |
| Daphnet | 3 | 5 | 0.005 | 0.02 |
| Daphnet | 3 | 10 | 0.01 | 0.03 |
| Daphnet | 3 | 30 | 0.061 | 0.116 |
| FoG-STAR | 1 | 5 | 0.011 | 0.0 |
| FoG-STAR | 1 | 10 | 0.034 | 0.011 |
| FoG-STAR | 1 | 30 | 0.056 | 0.022 |
| FoG-STAR | 2 | 5 | 0.022 | 0.0 |
| FoG-STAR | 2 | 10 | 0.033 | 0.033 |
| FoG-STAR | 2 | 30 | 0.077 | 0.066 |
| FoG-STAR | 3 | 5 | 0.033 | 0.011 |
| FoG-STAR | 3 | 10 | 0.043 | 0.033 |
| FoG-STAR | 3 | 30 | 0.087 | 0.12 |

## Reading
- Primary measure (per-participant AUPRC): no improvement in any of 6 cells; significantly worse on FoG-STAR at H = 3 s (uncorrected).
- AUROC is higher on Daphnet (interval above zero only at H = 1 s) and lower on FoG-STAR (below zero only at H = 1 s).
- Event sensitivity stays at or below 12% even at 30 false alarms per hour.
- Conclusion: the richer representation is not a better predictor. The baselines differ by dataset (Daphnet: 7 models incl. networks on other inputs; FoG-STAR: 3 classical models).
