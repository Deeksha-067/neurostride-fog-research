# Movement-conditioned alarm scores
Script `scripts/movement_conditioned_alarms_20261214.py` (method in docstring). K=60, warm-up=60.

## Event sensitivity at fixed false-alarm rates
| dataset | horizon_s | fa_per_h | events | raw | self | conditioned | movement |
|---|---|---|---|---|---|---|---|
| Daphnet | 1 | 5 | 197 | 0.005 | 0.025 | 0.0 | 0.0 |
| Daphnet | 1 | 10 | 197 | 0.015 | 0.025 | 0.0 | 0.005 |
| Daphnet | 1 | 30 | 197 | 0.015 | 0.096 | 0.025 | 0.02 |
| Daphnet | 2 | 5 | 197 | 0.01 | 0.02 | 0.0 | 0.0 |
| Daphnet | 2 | 10 | 197 | 0.02 | 0.041 | 0.005 | 0.005 |
| Daphnet | 2 | 30 | 197 | 0.066 | 0.091 | 0.036 | 0.046 |
| Daphnet | 3 | 5 | 198 | 0.005 | 0.03 | 0.005 | 0.0 |
| Daphnet | 3 | 10 | 198 | 0.01 | 0.066 | 0.005 | 0.005 |
| Daphnet | 3 | 30 | 198 | 0.061 | 0.157 | 0.02 | 0.066 |
| FoG-STAR | 1 | 5 | 89 | 0.011 | 0.0 | 0.0 | 0.0 |
| FoG-STAR | 1 | 10 | 89 | 0.034 | 0.022 | 0.011 | 0.0 |
| FoG-STAR | 1 | 30 | 89 | 0.056 | 0.045 | 0.079 | 0.0 |
| FoG-STAR | 2 | 5 | 91 | 0.022 | 0.0 | 0.0 | 0.0 |
| FoG-STAR | 2 | 10 | 91 | 0.033 | 0.0 | 0.0 | 0.0 |
| FoG-STAR | 2 | 30 | 91 | 0.077 | 0.033 | 0.011 | 0.011 |
| FoG-STAR | 3 | 5 | 92 | 0.033 | 0.0 | 0.0 | 0.0 |
| FoG-STAR | 3 | 10 | 92 | 0.043 | 0.0 | 0.0 | 0.0 |
| FoG-STAR | 3 | 30 | 92 | 0.087 | 0.0 | 0.0 | 0.022 |

## Paired differences (95% participant bootstrap)
| dataset | horizon_s | fa_per_h | comparison | diff | ci_low | ci_high |
|---|---|---|---|---|---|---|
| Daphnet | 1 | 5 | conditioned - raw | -0.005 | -0.025 | 0.0 |
| Daphnet | 1 | 5 | conditioned - self | -0.025 | -0.039 | 0.0 |
| Daphnet | 1 | 5 | conditioned - movement | 0.0 | -0.015 | 0.0 |
| Daphnet | 1 | 10 | conditioned - raw | -0.015 | -0.052 | 0.006 |
| Daphnet | 1 | 10 | conditioned - self | -0.025 | -0.06 | -0.009 |
| Daphnet | 1 | 10 | conditioned - movement | -0.005 | -0.029 | 0.01 |
| Daphnet | 1 | 30 | conditioned - raw | 0.01 | -0.09 | 0.041 |
| Daphnet | 1 | 30 | conditioned - self | -0.071 | -0.137 | 0.011 |
| Daphnet | 1 | 30 | conditioned - movement | 0.005 | -0.075 | 0.059 |
| Daphnet | 2 | 5 | conditioned - raw | -0.01 | -0.027 | 0.0 |
| Daphnet | 2 | 5 | conditioned - self | -0.02 | -0.074 | 0.0 |
| Daphnet | 2 | 5 | conditioned - movement | 0.0 | -0.018 | 0.0 |
| Daphnet | 2 | 10 | conditioned - raw | -0.015 | -0.052 | 0.014 |
| Daphnet | 2 | 10 | conditioned - self | -0.036 | -0.109 | 0.0 |
| Daphnet | 2 | 10 | conditioned - movement | 0.0 | -0.031 | 0.026 |
| Daphnet | 2 | 30 | conditioned - raw | -0.03 | -0.118 | 0.042 |
| Daphnet | 2 | 30 | conditioned - self | -0.056 | -0.151 | 0.014 |
| Daphnet | 2 | 30 | conditioned - movement | -0.01 | -0.094 | 0.056 |
| Daphnet | 3 | 5 | conditioned - raw | 0.0 | -0.021 | 0.011 |
| Daphnet | 3 | 5 | conditioned - self | -0.025 | -0.057 | 0.003 |
| Daphnet | 3 | 5 | conditioned - movement | 0.005 | -0.015 | 0.012 |
| Daphnet | 3 | 10 | conditioned - raw | -0.005 | -0.043 | 0.012 |
| Daphnet | 3 | 10 | conditioned - self | -0.061 | -0.127 | -0.005 |
| Daphnet | 3 | 10 | conditioned - movement | 0.0 | -0.037 | 0.015 |
| Daphnet | 3 | 30 | conditioned - raw | -0.04 | -0.185 | 0.03 |
| Daphnet | 3 | 30 | conditioned - self | -0.136 | -0.211 | 0.0 |
| Daphnet | 3 | 30 | conditioned - movement | -0.045 | -0.161 | 0.033 |
| FoG-STAR | 1 | 5 | conditioned - raw | -0.011 | -0.043 | 0.012 |
| FoG-STAR | 1 | 5 | conditioned - self | 0.0 | -0.028 | 0.013 |
| FoG-STAR | 1 | 5 | conditioned - movement | 0.0 | 0.0 | 0.031 |
| FoG-STAR | 1 | 10 | conditioned - raw | -0.022 | -0.05 | 0.028 |
| FoG-STAR | 1 | 10 | conditioned - self | -0.011 | -0.033 | 0.034 |
| FoG-STAR | 1 | 10 | conditioned - movement | 0.011 | 0.0 | 0.062 |
| FoG-STAR | 1 | 30 | conditioned - raw | 0.022 | -0.043 | 0.091 |
| FoG-STAR | 1 | 30 | conditioned - self | 0.034 | 0.0 | 0.107 |
| FoG-STAR | 1 | 30 | conditioned - movement | 0.079 | 0.011 | 0.155 |
| FoG-STAR | 2 | 5 | conditioned - raw | -0.022 | -0.083 | 0.0 |
| FoG-STAR | 2 | 5 | conditioned - self | 0.0 | 0.0 | 0.0 |
| FoG-STAR | 2 | 5 | conditioned - movement | 0.0 | 0.0 | 0.0 |
| FoG-STAR | 2 | 10 | conditioned - raw | -0.033 | -0.103 | 0.0 |
| FoG-STAR | 2 | 10 | conditioned - self | 0.0 | 0.0 | 0.0 |
| FoG-STAR | 2 | 10 | conditioned - movement | 0.0 | -0.008 | 0.0 |
| FoG-STAR | 2 | 30 | conditioned - raw | -0.066 | -0.119 | 0.0 |
| FoG-STAR | 2 | 30 | conditioned - self | -0.022 | -0.06 | 0.032 |
| FoG-STAR | 2 | 30 | conditioned - movement | 0.0 | -0.035 | 0.044 |
| FoG-STAR | 3 | 5 | conditioned - raw | -0.033 | -0.08 | 0.0 |
| FoG-STAR | 3 | 5 | conditioned - self | 0.0 | 0.0 | 0.0 |
| FoG-STAR | 3 | 5 | conditioned - movement | 0.0 | 0.0 | 0.0 |
| FoG-STAR | 3 | 10 | conditioned - raw | -0.043 | -0.093 | 0.0 |
| FoG-STAR | 3 | 10 | conditioned - self | 0.0 | 0.0 | 0.0 |
| FoG-STAR | 3 | 10 | conditioned - movement | 0.0 | -0.022 | 0.0 |
| FoG-STAR | 3 | 30 | conditioned - raw | -0.087 | -0.149 | -0.021 |
| FoG-STAR | 3 | 30 | conditioned - self | 0.0 | -0.038 | 0.026 |
| FoG-STAR | 3 | 30 | conditioned - movement | -0.022 | -0.057 | 0.038 |

## Reading
- The idea tested (judge each score against the participant's own past at a similar movement level) does NOT help. It is no better than the raw score and on Daphnet worse than ignoring movement (H1 and H3 at 10/h).
- Scoring against the participant's whole past ("self") has higher point estimates than raw on Daphnet and lower ones on FoG-STAR; that difference was not tested and is not a finding.
- All sensitivities are below 16% even at 30 false alarms per hour.
- Earlier work already sets thresholds from a participant's preceding data, so causal self-normalisation is not new in itself.
