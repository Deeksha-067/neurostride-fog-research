# Longer history and context
Script `scripts/long_history_context_20261214.py` (plan fixed in docstring).

## Per-participant AUPRC (differences with 95% intervals)
| dataset | H | subjects | AUPRC old | AUPRC short | AUPRC hist | AUPRC context | hist-old | context-old | hist-short | context-hist | AUROC old | AUROC context |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Daphnet | 1 | 8 | 0.114 | 0.108 | 0.094 | 0.09 | -0.020 [-0.094, +0.033] | -0.024 [-0.085, +0.017] | -0.015 [-0.044, +0.017] | -0.004 [-0.021, +0.011] | 0.773 | 0.824 |
| Daphnet | 2 | 8 | 0.165 | 0.156 | 0.152 | 0.162 | -0.013 [-0.061, +0.030] | -0.003 [-0.057, +0.046] | -0.004 [-0.017, +0.010] | +0.010 [-0.002, +0.022] | 0.791 | 0.816 |
| Daphnet | 3 | 8 | 0.187 | 0.209 | 0.204 | 0.215 | +0.018 [-0.038, +0.066] | +0.028 [-0.026, +0.073] | -0.005 [-0.021, +0.011] | +0.011 [+0.003, +0.018] | 0.759 | 0.816 |
| FoG-STAR | 1 | 15 | 0.182 | 0.145 | 0.112 | 0.117 | -0.069 [-0.149, +0.013] | -0.065 [-0.148, +0.017] | -0.033 [-0.098, +0.008] | +0.005 [-0.017, +0.027] | 0.745 | 0.629 |
| FoG-STAR | 2 | 15 | 0.213 | 0.186 | 0.196 | 0.204 | -0.016 [-0.072, +0.042] | -0.009 [-0.065, +0.050] | +0.010 [-0.052, +0.064] | +0.008 [-0.007, +0.024] | 0.718 | 0.667 |
| FoG-STAR | 3 | 15 | 0.297 | 0.218 | 0.261 | 0.27 | -0.036 [-0.109, +0.038] | -0.027 [-0.109, +0.059] | +0.044 [+0.008, +0.077] | +0.009 [-0.009, +0.028] | 0.686 | 0.687 |

## Event sensitivity
| dataset | H | fa_per_h | old | short | hist | context |
|---|---|---|---|---|---|---|
| Daphnet | 1 | 5 | 0.005 | 0.015 | 0.015 | 0.01 |
| Daphnet | 1 | 10 | 0.015 | 0.015 | 0.015 | 0.01 |
| Daphnet | 1 | 30 | 0.015 | 0.046 | 0.03 | 0.046 |
| Daphnet | 2 | 5 | 0.01 | 0.005 | 0.02 | 0.01 |
| Daphnet | 2 | 10 | 0.02 | 0.03 | 0.02 | 0.01 |
| Daphnet | 2 | 30 | 0.066 | 0.066 | 0.051 | 0.051 |
| Daphnet | 3 | 5 | 0.005 | 0.02 | 0.015 | 0.035 |
| Daphnet | 3 | 10 | 0.01 | 0.03 | 0.025 | 0.035 |
| Daphnet | 3 | 30 | 0.061 | 0.116 | 0.106 | 0.106 |
| FoG-STAR | 1 | 5 | 0.011 | 0.0 | 0.0 | 0.0 |
| FoG-STAR | 1 | 10 | 0.034 | 0.011 | 0.0 | 0.0 |
| FoG-STAR | 1 | 30 | 0.056 | 0.022 | 0.022 | 0.011 |
| FoG-STAR | 2 | 5 | 0.022 | 0.0 | 0.0 | 0.022 |
| FoG-STAR | 2 | 10 | 0.033 | 0.033 | 0.0 | 0.022 |
| FoG-STAR | 2 | 30 | 0.077 | 0.066 | 0.066 | 0.055 |
| FoG-STAR | 3 | 5 | 0.033 | 0.011 | 0.0 | 0.0 |
| FoG-STAR | 3 | 10 | 0.043 | 0.033 | 0.0 | 0.011 |
| FoG-STAR | 3 | 30 | 0.087 | 0.12 | 0.087 | 0.087 |

## Reading
- Primary (hist - old, context - old, 12 intervals): all include zero. Point estimates are positive only for Daphnet H = 3 s (+0.018, +0.028); the other ten are negative or near zero. No improvement can be claimed.
- Longer history did not beat the 3 s features in general; it recovered part of the FoG-STAR H = 3 s loss (hist - short +0.044 [+0.008, +0.077], uncorrected) and context added +0.011 on Daphnet H = 3 s (uncorrected). Two of 24 secondary intervals excluding zero is about what chance gives.
- AUROC is higher with context on Daphnet (0.82 vs 0.77, 0.79, 0.76) but not tested and not matched by AUPRC; lower on FoG-STAR H = 1, 2.
- Event sensitivity stays at or below 12% at 30 false alarms per hour for every arm.
- Conclusion: neither a longer look-back nor simple movement/turning context fixes the weak pre-onset signal with these features.
