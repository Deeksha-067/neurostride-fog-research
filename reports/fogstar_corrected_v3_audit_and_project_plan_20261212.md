# FoG-STAR corrected-v3 audit and completion plan
Date: 2026-12-12. Read-only audit of local files; nothing re-run, nothing modified.

## A. What was verified
- v3 runner SHA-256 (f99481f9...4A74) matches `reports/corrected_v3_code_sha256_20261128.txt`.
- Ledger `fogstar_corrected_sha256_20261128_corrected_v3.txt` lists inputs and outputs (raw sensor_data.csv, 3 candidate + 3 manifest files). Output hashes not yet re-computed (TODO in Phase 1).
- Protocol in code: outer 22-fold LOSO; inner GroupKFold(5) by subject; negatives sampled 3:1 for fitting only; inner validation on complete candidate streams; Platt calibration and F1-maximising threshold from inner OOF only; explicit assertion that the held-out subject is not in training. No test-subject leakage found in the code path.
- Models: Logistic Regression and HistGradientBoosting only (no RF, XGBoost, CNN, LSTM, CNN-LSTM). 24 IMU channels x 6 summary features per 3 s window.

## B. Pooled event-level results (recomputed from fold metrics; 22 subjects, 1.009 eligible-candidate hours total)
| H | Model | Events | Detected | Sensitivity | False-alarm episodes | FA / candidate-hour |
|---|-------|-------:|---------:|------------:|---------------------:|--------------------:|
| 1 | LR  | 89 | 30 | 0.337 | 108 | 107 |
| 1 | HGB | 89 | 34 | 0.382 | 162 | 161 |
| 2 | LR  | 91 | 45 | 0.495 | 80  | 79  |
| 2 | HGB | 91 | 47 | 0.516 | 194 | 192 |
| 3 | LR  | 92 | 44 | 0.478 | 78  | 77  |
| 3 | HGB | 92 | 58 | 0.630 | 138 | 137 |

Window-level (CPU LOSO baseline, fixed 0.5): AUROC 0.67-0.74, AUPRC 0.06-0.17 against prevalence 0.025-0.073. Paired bootstrap LR-HGB AUPRC difference: significant only at H1 (favours HGB); CIs for H2/H3 include 0.

## C. Findings (ordered by importance)
1. **False-alarm burden is not clinically usable.** 77-192 false-alarm episodes per eligible hour, versus the 0.5-2/h targets used on Daphnet. Cause: threshold objective is F1 (thresholds 0.04-0.12 on calibrated probabilities), not a false-alarm cap. The FoG-STAR and Daphnet operating-point policies are therefore NOT comparable; do not report them side by side.
2. **Exposure denominator is only ~1.0 h** (3,632 one-second anchors) and is anchor-hours, not wall-clock time, after event guards. FA/h from such a small, guard-filtered stream is unstable and likely inflated or distorted. Need wall-clock exposure from raw timestamps.
3. **Event denominator is 89-92, not 101**; events with too-short history or FoG in the observation window are excluded (5-8 short, 4-8 FoG-in-window). Per Daphnet-style "forecastable" logic this is defensible, but must be reported as a coverage limitation. 15 of 22 subjects have eligible events; 7 contribute none, so per-subject sensitivity is undefined for them.
4. **Sensitivity is concentrated in few subjects.** E.g. H2 LR: subjects 2, 11, 15, 21 detect 36 of 45 detections; subjects 1, 3, 9, 19, 20 detect 0 of 35 events. Pooled sensitivity hides this.
5. **Calibration is fit on all inner OOF at full prevalence, then applied to a model trained on 3:1 resampled data**; the code itself flags this as approximate. The tiny ECE (0.025-0.07) is dominated by the ~97% negatives and does not show positive-class reliability.
6. **"Abstention" is a margin from the decision threshold, not epistemic uncertainty**; AURC is computed on decision errors at a poor operating point. This does not yet address the research objective (RQ5).
7. **Robustness is feature-level only** (set a sensor's feature columns to NaN / missing=1; 10% SD Gaussian noise), not raw-signal dropout or noise; missing-indicator features are in the model (`add_indicator=True`), so missingness itself can be a predictive signal and was not tested for shortcutting.
8. **Task confound unchecked:** Task 7 FoG-heavy and Task 2 FoG-free; no task-stratified or task-held-out evaluation, no check whether the model recognises the task instead of pre-FoG.
9. **Code hygiene (non-fatal):** dead placeholder inner loop (lines 325-330, 320-324) fits nothing but wastes compute; `reports/` hash ledger lists the summary JSON twice; the ledger does not include the runner script itself.
10. **Handover discrepancy:** handover says FoG-STAR modelling "not verified completed". In fact two corrected-v3 model families, bootstrap CIs, feature-level robustness and margin abstention exist locally. They are partial (see list above), not final.
11. **Provenance gap:** Daphnet outputs (210 checkpoints, runner, event evaluator) are on the GPU server only; no git repo anywhere verified.

## D. Completion plan (scope preserved; order from handover)
Phase 0 - Provenance: init git locally, record hashes of all frozen inputs/outputs, sync with server, identify remote. Re-verify v3 output hashes.
Phase 1 - Daphnet close-out (server): run the LR exact-OOF-boundary diagnostic; consolidate 7-model per-subject tables (sensitivity, FA/h, lead time, AUPRC, Brier, ECE); missed/false-alarm analysis; threshold stability. No change to the frozen benchmark.
Phase 2 - FoG-STAR benchmark v4 (new timestamped outputs, v3 kept frozen): same 7 models as Daphnet (RF, XGBoost, 1D-CNN, LSTM, CNN-LSTM added); wall-clock exposure; false-alarm-capped thresholds at 0.5/1/2 FA/h from inner OOF plus F1 reported separately; lead time; per-subject/per-task tables; task-held-out analysis.
Phase 3 - Sensor-quality gate: missingness by sensor/subject/task, flatline/discontinuity/noise detectors, good/degraded/unsuitable classes; evaluated by synthetic corruption on raw signal (false accept/reject).
Phase 4 - Uncertainty: isotonic/temperature vs Platt, subject-level calibration, positive-class reliability, ensemble disagreement; calibration under prevalence shift.
Phase 5 - Abstention: gate + uncertainty-driven selective prediction, coverage-risk and coverage-sensitivity/FA curves, per-subject abstention rates.
Phase 6 - Robustness: raw-signal channel dropout and noise, missing-indicator ablation, task variation, Daphnet<->FoG-STAR transfer on compatible channels (ankle/back/wrist IMU mapping; failed transfer is reported).
Phase 7 - Explainability and error analysis; ResearchMemoryStore review workflow for lessons (reviewer distinct from originator and submitter).
Phase 8 - Literature review, manuscript, reproducibility package; claims limited to evidence.

## E. Not claimed
No clinical effectiveness, no demonstrated anticipatory benefit at usable false-alarm rates, no cross-dataset generalisation, no benefit from abstention or the multi-agent framework yet.
