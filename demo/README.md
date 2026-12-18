# Demo: replay on a recorded participant

![replay](neurostride_replay.gif)

This is a **replay of recorded data**, not a live device and not a clinical tool. The risk score comes from a model that never saw this participant (leave-one-subject-out). It predicts "a freeze starts within 10 s". That result is **not confirmed** (see `reports/risk_score_checks_20261218.md`).

Selection rule, fixed before drawing: the participant with the median score, not the best one. The alarm threshold (10 false alarms per hour over Daphnet) was set using test labels, so it is illustrative.

Details: participant S05, recording S05R01, per-participant AUPRC 0.466 (median of 8), threshold 0.783; freezes 40, warned 4, alarms 6, false 3, minutes 19.9.

Gaps in the score line are stretches with no prediction window (during and just after freezes).

Regenerate: `python scripts/make_figures_demo.py`
