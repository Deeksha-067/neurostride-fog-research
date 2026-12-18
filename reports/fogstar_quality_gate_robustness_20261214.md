# FoG-STAR: sensor corruption and quality gate
Script `scripts/fogstar_quality_gate_robustness_20261214.py` (method in docstring).

## Gate flags (share of windows)
| kind | windows | corrupted_sensor_flagged | degraded | unsuitable |
|---|---|---|---|---|
| clean | 10896 | 0.0 | 0.175 | 0.071 |
| dropout | 43584 | 1.0 | 0.798 | 0.202 |
| flatline | 43584 | 1.0 | 0.798 | 0.202 |
| noise | 43584 | 1.0 | 0.798 | 0.202 |
| spikes | 43584 | 0.796 | 0.653 | 0.174 |

## AUPRC, mean over the corrupted sensor
| horizon_s | kind | ungated | gated | prevalence |
|---|---|---|---|---|
| 1 | clean | 0.066 | 0.063 | 0.025 |
| 1 | dropout | 0.063 | 0.06 | 0.025 |
| 1 | flatline | 0.054 | 0.06 | 0.025 |
| 1 | noise | 0.049 | 0.06 | 0.025 |
| 1 | spikes | 0.056 | 0.058 | 0.025 |
| 2 | clean | 0.142 | 0.132 | 0.049 |
| 2 | dropout | 0.121 | 0.113 | 0.049 |
| 2 | flatline | 0.105 | 0.113 | 0.049 |
| 2 | noise | 0.109 | 0.113 | 0.049 |
| 2 | spikes | 0.113 | 0.109 | 0.049 |
| 3 | clean | 0.168 | 0.165 | 0.073 |
| 3 | dropout | 0.153 | 0.148 | 0.073 |
| 3 | flatline | 0.135 | 0.148 | 0.073 |
| 3 | noise | 0.149 | 0.148 | 0.073 |
| 3 | spikes | 0.147 | 0.144 | 0.073 |

## Reading
- The gate catches injected dropout, flatline and noise in all windows and spikes in 80%. These are strong synthetic faults, so detection is the easy part.
- It also flags about 25% of CLEAN windows (17.5% degraded, 7.1% unsuitable): the false-rejection rate is too high.
- Masking the flagged sensor helps for flatline at H2/H3 and H1, and for noise at H1/H2, is neutral or worse for dropout and spikes, and slightly lowers clean AUPRC. No consistent benefit; differences are small and untested.
