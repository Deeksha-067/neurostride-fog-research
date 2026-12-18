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

## Update 2026-12-15
Done since the last note (all exploratory, reports in `reports/*_20261214.md`, scripts in `scripts/*_20261214.py`): uncertainty/abstention/task analysis; FoG-STAR sensor-quality gate and corruption test; Daphnet<->FoG-STAR transfer; movement-conditioned alarms; richer-feature models; quick literature comparison; 1-D ConvNeXt with and without Kaggle pretraining.
Findings: none of the new models or methods improved on the existing ones (see paper sections 2.7-2.13). Abstention discards pre-FoG windows; cross-dataset transfer is poor; the sensor gate flags ~25% of clean windows.
Suggested framing: strict event-level evaluation with chance and movement controls (a possible contribution only after a systematic literature search).
Not done: systematic literature review, Introduction, FoG-STAR deep models on the GPU server, multi-agent framework.
Local-only (not committed): data/ (raw data and the Kaggle zip, which must not be shared), server_frozen/, outputs/convnext_*.
Server: the upload of fog_train.zip etc. is in ~/fog_convnext (and the home folder) on the GPU server; can be deleted. The SSH login failed at the end of the session.

Also tried 2026-12-15: longer look-back and movement/turning context (`reports/long_history_context_20261214.md`): no improvement. Untried ideas: risk-score or early-detection targets, personalisation, multi-sensor deep model on FoG-STAR.

Risk-score target tried 2026-12-17 (`reports/risk_score_20261215.md`): first positive signal, Daphnet only (beats movement baseline, W = 10-30 s); not on FoG-STAR. Needs stricter confirmation (multiple-comparison correction, block-shift chance null, different seed) before any claim.

Stricter checks 2026-12-18 (`reports/risk_score_checks_20261218.md`): risk-score result NOT confirmed under the preset rule (Holm p only < 0.05 at W = 10 on Daphnet, n = 8); direction consistent across seeds, beats shift null and trunk-LR rival. Natural next step: test it on the Kaggle lower-back data (100+ participants; data/raw/kaggle, academic use allowed, do not share).

## Update 2026-12-18 (end)
Kaggle confirmation test skipped by the user (it needed the subject-list files, `tdcsfog_metadata.csv` and `defog_metadata.csv`, from Kaggle). Paper draft restructured into a full outline (`paper/methods_and_results_draft.md`): abstract draft, related work (preliminary), methods 3.1-3.8, results 4.1-4.8, discussion draft, limitations, to-do. Still missing: Introduction, systematic literature review, figures, verification of partly read papers and the FoG-STAR article, ethics statements.

## Update 2026-12-18 (literature review)
Quick web literature review done (`reports/literature_review_20261218.md`, protocol `reports/literature_review_protocol_20261218.md`). Read (first ~40k characters verbatim): Pardoel 2019, Elbatanouny 2024, Gregorčič 2025, Sukmana 2026 preprint. medRxiv "Freezing Prediction Horizon" blocked (403). In what was read, no prediction study reported false alarms per hour, movement-controlled scores, abstention or a 10-30 s risk target; this is NOT enough for a novelty claim. Paper section 2 updated. Next: systematic search with screening log and full reads.

## Update 2026-12-18 (figures, demo, search, Introduction)
Figures in `paper/figures`, replay in `demo/`, Europe PMC search (`reports/literature_search_20261218.md`), Introduction and Related work written. A 2026 preprint already reports event-level false alarms on both datasets. Still open: systematic review, full-text reads, Kaggle test, ethics statements.
