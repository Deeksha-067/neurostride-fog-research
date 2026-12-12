# Project status (paused 2026-12-12)

## Done
- Daphnet: threshold diagnostic v2 (verified against frozen code, 90/90), consolidation, chance test, missed-event analysis, movement check.
- FoG-STAR: v3 audit, v4 full run (LR, HGB, RF), chance and movement checks.
- Paper: `paper/methods_and_results_draft.md`.

## Key findings (see `reports/*_20261212*`)
- Weak pre-event signal on both datasets, partly movement; no detection above chance at 1 FA/h.
- Handover's Daphnet "1 FA/h" totals (9/6/0) are pooled over 7 models x 3 targets.
- First diagnostic (v1) is superseded; do not cite it.

## Open
1. `[VERIFY]` items in the draft; literature review, introduction, related work.
2. Decide: run uncertainty/abstention, or retitle the paper as an evaluation study (check with supervisor/co-authors).
3. Sensor-quality gate, robustness, cross-dataset tests, FoG-STAR deep models and XGBoost, task-held-out analysis.

## Where things are
- Repo: github.com/Deeksha-067/neurostride-fog-research (private), branch `main`.
- Not in the repo: `data/` (raw data) and `server_frozen/` (copies of server runner, evaluator, fold metrics, predictions) on the laptop.
- Frozen Daphnet benchmark stays on the GPU server: `~/parkinsons-fog-research/outputs/daphnet_nested_loso_corrected_20261130T114543Z`.
- Diagnostic v2 output is on the server only: `outputs/daphnet_lr_exact_threshold_diagnostic_v2_20261212T102619Z`.
