# Risk-score target (freeze begins within W seconds)
Script `scripts/risk_score_20261215.py` (plan fixed in docstring).

## Per-participant AUPRC (differences with 95% intervals)
| dataset | W | subjects | windows | positive share | recent-FoG share | AUPRC model | AUPRC movement | model-movement | AUROC model | AUROC movement | no-recent model-movement | AUPRC task | model-task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Daphnet | 10 | 8 | 15122 | 0.099 | 0.185 | 0.41 | 0.248 | +0.162 [+0.100, +0.234] | 0.789 | 0.682 | +0.142 [+0.064, +0.218] | nan | nan |
| Daphnet | 20 | 8 | 14967 | 0.159 | 0.186 | 0.497 | 0.345 | +0.152 [+0.077, +0.233] | 0.765 | 0.674 | +0.157 [+0.038, +0.280] | nan | nan |
| Daphnet | 30 | 8 | 14823 | 0.199 | 0.188 | 0.536 | 0.406 | +0.130 [+0.026, +0.231] | 0.73 | 0.659 | +0.121 [-0.031, +0.263] | nan | nan |
| FoG-STAR | 10 | 15 | 2783 | 0.182 | 0.151 | 0.48 | 0.411 | +0.069 [-0.025, +0.147] | 0.713 | 0.652 | +0.002 [-0.115, +0.102] | 0.346 | +0.134 [+0.048, +0.221] |
| FoG-STAR | 20 | 14 | 2045 | 0.326 | 0.147 | 0.557 | 0.527 | +0.031 [-0.087, +0.136] | 0.587 | 0.613 | +0.001 [-0.116, +0.109] | 0.513 | +0.044 [-0.098, +0.166] |
| FoG-STAR | 30 | 11 | 1442 | 0.459 | 0.148 | 0.628 | 0.723 | -0.096 [-0.217, +0.009] | 0.522 | 0.619 | -0.136 [-0.246, -0.039] | 0.641 | -0.014 [-0.082, +0.056] |

## Alarm-level sensitivity
| dataset | W | fa_per_h | chance | model | movement | task |
|---|---|---|---|---|---|---|
| Daphnet | 10 | 5 | 0.014 | 0.058 | 0.0 | nan |
| Daphnet | 10 | 10 | 0.027 | 0.174 | 0.004 | nan |
| Daphnet | 10 | 30 | 0.08 | 0.317 | 0.183 | nan |
| Daphnet | 20 | 5 | 0.027 | 0.107 | 0.0 | nan |
| Daphnet | 20 | 10 | 0.054 | 0.171 | 0.004 | nan |
| Daphnet | 20 | 30 | 0.154 | 0.538 | 0.538 | nan |
| Daphnet | 30 | 5 | 0.041 | 0.089 | 0.0 | nan |
| Daphnet | 30 | 10 | 0.08 | 0.178 | 0.008 | nan |
| Daphnet | 30 | 30 | 0.221 | 0.627 | 0.627 | nan |
| FoG-STAR | 10 | 5 | 0.014 | 0.038 | 0.0 | 0.0 |
| FoG-STAR | 10 | 10 | 0.027 | 0.076 | 0.0 | 0.0 |
| FoG-STAR | 10 | 30 | 0.08 | 0.253 | 0.013 | 0.063 |
| FoG-STAR | 20 | 5 | 0.027 | 0.114 | 0.0 | 0.0 |
| FoG-STAR | 20 | 10 | 0.054 | 0.186 | 0.0 | 0.0 |
| FoG-STAR | 20 | 30 | 0.154 | 0.3 | 0.0 | 0.114 |
| FoG-STAR | 30 | 5 | 0.041 | 0.034 | 0.0 | 0.0 |
| FoG-STAR | 30 | 10 | 0.08 | 0.102 | 0.0 | 0.0 |
| FoG-STAR | 30 | 30 | 0.221 | 0.288 | 0.017 | 0.136 |

## Reading
- Daphnet: the model beat the movement-only baseline in all three cells (differences +0.13 to +0.16 AUPRC; AUPRC 0.41/0.50/0.54 against prevalence 0.10/0.16/0.20). The restriction to windows with no FoG in the previous 30 s kept W = 10 and 20 above zero; W = 30 did not (interval includes zero). Alarm level: 17-18% of freeze episodes caught at 10 false alarms per hour against 3-8% by chance (analytic Poisson level); at 30 per hour with W = 20 and 30 the movement baseline caught as many as the model.
- FoG-STAR: no evidence of benefit. Model minus movement includes zero in all cells (negative at W = 30; AUROC 0.52). Model beat the task-only baseline only at W = 10. Alarm level at 10-30 false alarms per hour is above the analytic chance level at W = 10 and 20 only. Far fewer windows survive the end-of-recording rule (2783, 2045, 1442) and 15, 14, 11 test participants have both classes.
- Evidence is from one dataset and one pass, six primary intervals not corrected for multiple comparisons (the Daphnet W = 30 interval, lower end +0.026, would probably not survive). The chance level is analytic and ignores alarm clustering. Thresholds are swept on test data. Features were chosen after earlier looks at the same data.
- Conclusion: the first positive signal in this project, limited to Daphnet and needing stricter confirmation before any claim.
