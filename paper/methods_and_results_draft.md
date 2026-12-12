# Anticipating freezing of gait in unseen people: an event-level evaluation on two wearable-sensor datasets

*Working draft, 2026-12-12. Methods and Results only. `[VERIFY]` marks items not yet checked against a primary source. `Source:` lines point to project files and are to be removed before submission.*

## 1. Methods

### 1.1 Study question
Can freezing of gait (FoG) onset be anticipated 1, 2 or 3 s ahead, from 3 s of wearable inertial data, in people not seen during training, at a usable false-alarm rate? Two datasets were analysed separately and never merged.

### 1.2 Datasets
**Daphnet** `[VERIFY citation: Bächlin et al., 2010]`: 17 recordings from 10 participants, nine accelerometer channels (ankle, thigh, trunk; three axes each) `[VERIFY placement and units]`, median sampling interval 16 ms. The audit found 237 FoG bouts.

**FoG-STAR** `[VERIFY citation and protocol]`: 22 participants, 7 tasks, 3 sessions, about 60 Hz, inertial sensors at both ankles, back and wrist (accelerometer and gyroscope, 24 channels). The audit found 101 contiguous labelled FoG periods in 16 participants and 356,792 missing sensor cells. These periods have not been verified as clinical episodes.

`Source: reports/combined_dataset_audit_20261128.md, daphnet_audit_20261128.md, fogstar_audit_20261128.md`

### 1.3 Prediction windows
Windows were 3 s long, taken every 1 s, separately for each horizon H. A window was positive if FoG began within H after its end. Windows containing FoG, and windows within 3 s after a FoG period, were excluded. Daphnet windows also had to lie entirely within annotated experiment time. An event was eligible only if at least one candidate window could have predicted it: 197 events at H = 1 and 2 s and 198 at H = 3 s for Daphnet; 89, 91 and 92 for FoG-STAR.

`Source: scripts/build_daphnet_continuous_loso.py, build_fogstar_horizon_manifests.py`

### 1.4 Validation and training
Both datasets used leave-one-subject-out testing with inner subject-grouped cross-validation. Probability calibration (logistic) and alarm thresholds were fitted only on inner out-of-fold predictions. Negative windows were subsampled to at most 3:1 for model fitting; validation and test streams were not subsampled.

| | Daphnet | FoG-STAR |
|---|---|---|
| Outer folds | 10 | 22 |
| Inner folds | one per training subject (9) | 5 grouped |
| Inputs | 120 engineered features; raw 9 x 193 windows for networks | 144 features (mean, SD, RMS, range, median absolute difference, missing fraction for each of 24 channels) |
| Models | logistic regression (LR), random forest (RF), XGBoost, histogram gradient boosting (HGB), 1D-CNN, LSTM, CNN-LSTM | LR, HGB, RF |

The Daphnet networks were trained for 24 epochs with AdamW (learning rate 8e-4, weight decay 1e-4), class-weighted binary cross-entropy and per-channel scaling fitted on the training partition. No hyperparameter search is claimed.

`Source: server_frozen/run_daphnet_nested_loso_corrected_*.py, scripts/run_fogstar_v4_fa_capped_20261212.py`

### 1.5 Alarms, events and operating points
The two pipelines define detection differently, so their results are **not directly comparable**.

| | Daphnet | FoG-STAR |
|---|---|---|
| Alarm merging | positive windows at most 3 s apart | at most 1.5 s apart |
| Detection | alarm episode *starts* in [onset - H, onset] | *any* window in the episode has onset within H |
| Matching | one-to-one | one-to-one |
| False-alarm denominator | hours of candidate-window segments | candidate-anchor hours (also reported per recording wall-clock hour) |

Primary operating points capped false alarms at 0.5, 1 and 2 per hour, maximising event sensitivity on inner predictions. The Daphnet threshold grid had 201 quantiles; FoG-STAR used 300. FoG-STAR also reports the window-F1-maximising threshold as a secondary point.

### 1.6 Additional analyses
These were added after the benchmark results were known and are **exploratory**.
- **Threshold grid (Daphnet, LR):** the 201-quantile grid was compared with every distinct calibrated inner score, reusing the frozen code.
- **Chance comparison:** Daphnet placed each model's number of alarms per recording at random candidate times (20,000 runs, 1 per hour target). FoG-STAR circularly shifted each recording's alarm sequence (5,000 runs), which preserves episode structure.
- **Score rise (Daphnet and FoG-STAR):** the highest score before each event was ranked against event-free stretches from the same participant (percentile; 50% is chance).
- **Movement matching:** the ranking was repeated against only the stretches closest in movement intensity (standard deviation of acceleration magnitude); 200 stretches for Daphnet, 30 for FoG-STAR. Intervals are 95% bootstrap intervals over participants.

`Source: scripts/daphnet_*_20261212.py, scripts/fogstar_v4_chance_and_movement_checks_20261212.py`

## 2. Results

### 2.1 Window-level discrimination exceeded prevalence

| Dataset (models) | H | Mean AUPRC range | Prevalence |
|---|---|---|---|
| Daphnet (7) | 1 s | 0.035-0.116 | 0.019 |
| | 2 s | 0.065-0.182 | 0.037 |
| | 3 s | 0.095-0.187 | 0.054 |
| FoG-STAR (3) | 1 s | 0.115-0.214 | 0.042 |
| | 2 s | 0.185-0.196 | 0.083 |
| | 3 s | 0.213-0.270 | 0.125 |

Values are means over participants with events.

`Source: reports/daphnet_consolidation_20261212.md, fogstar_v4_results_20261212.md`

### 2.2 Few events were detected under false-alarm caps
**Daphnet, 1 false alarm per hour target.** No model detected more than 2 events: RF 2 of 197 at H = 1 s (5.19 false alarms per hour), HGB 2 of 197 at H = 2 s (0.95), and none of 198 at H = 3 s. Across all targets, 20, 16 and 13 of 210 participant-level operating points exceeded their cap at H = 1, 2 and 3 s.

**FoG-STAR, 1 false alarm per hour target.** Every model detected 0 or 1 events at every horizon. The monitored stream was about 1 anchor-hour (1.5 wall-clock hours), so caps of 0.5, 1 and 2 per hour gave nearly identical operating points.

**FoG-STAR, F1-maximising threshold.** Sensitivity was 26-69%, with about 57-121 false alarms per wall-clock hour.

| H | Events | LR | HGB | RF |
|---|---|---|---|---|
| 1 s | 89 | 27 | 31 | 23 |
| 2 s | 91 | 47 | 47 | 50 |
| 3 s | 92 | 44 | 60 | 63 |

`Source: reports/daphnet_consolidation_20261212.md, outputs/fogstar_v4_fa_capped_20261212T181340/`

### 2.3 Threshold resolution did not explain the Daphnet misses
The exact search reproduced all 90 frozen LR thresholds when run on the original grid. It found a few additional events on inner data (4 at H = 2 s and 3 at H = 3 s, cap 2 per hour, summed over folds) but none on held-out participants. Even thresholds chosen *using the test labels* (an upper bound, not a result) detected at most 5 of 197 events at 1 false alarm per hour.

`Source: reports/daphnet_lr_threshold_grid_diagnostic_v2_results_20261212.md, daphnet_missed_events_20261212.md`

### 2.4 Comparison with chance
At the 1 per hour target, no Daphnet cell survived correction for 21 tests (smallest p = 0.027), and no FoG-STAR cell differed from chance. At the FoG-STAR F1-maximising threshold, all 9 cells exceeded the shifted-alarm distribution nominally and 7 survived Bonferroni correction over 18 tests (for example HGB at H = 1 s: 31 detections against 11.5 expected, p = 0.0002). These cells operate at false-alarm rates far too high for use.

`Source: reports/daphnet_random_alarm_baseline_20261212.md, fogstar_v4_checks_20261212.md`

### 2.5 Part of the pre-event score rise was movement

| Dataset, model group | Unmatched percentile | Movement-matched | Movement intensity alone |
|---|---|---|---|
| Daphnet, 1D-CNN | 78-83% | 69-75% | 73-74% |
| Daphnet, CNN-LSTM | 73-81% | 61-70% | 73-74% |
| Daphnet, LR/RF/XGBoost/HGB | 74-78% | 58-66% | 73-74% |
| Daphnet, LSTM | 57-68% | 45-54% | 73-74% |
| FoG-STAR, LR/HGB/RF | 61-71% | 54-69% | 62-67% |

Matched intervals lay above 50% at all horizons for the Daphnet 1D-CNN and CNN-LSTM, and in 8 of 9 FoG-STAR cells. These intervals are not corrected for multiple comparisons and rest on 8 (Daphnet) and 15 (FoG-STAR) participants with events.

`Source: reports/daphnet_movement_matched_20261212.md, fogstar_v4_checks_20261212.md`

### 2.6 Summary
Both datasets showed a weak pre-event pattern. Movement intensity accounted for part of it. None of the evaluated models turned it into event detection better than chance at 1 false alarm per hour. Window-level scores and high-false-alarm sensitivity alone would have suggested more anticipatory ability than the capped event-level evaluation supports.

## 3. Limitations
- Small samples and few events; low power to detect small effects.
- Event and alarm definitions differ between datasets.
- Turning and gait initiation were not controlled and may explain the remaining score rise.
- The random-alarm test for Daphnet does not restrict alarms to walking.
- FoG-STAR covers classical models only.
- No uncertainty or abstention method, sensor-quality gate, raw-signal robustness test or cross-dataset transfer has been evaluated in this draft. An earlier FoG-STAR run explored margin-based abstention and feature-level perturbation; it does not establish either.
- Annotation boundaries were not independently verified. No clinical effectiveness is claimed.

## To do before submission
1. Verify dataset citations, sensor placement, ethics statements and task protocols.
2. Record server software versions (Python, PyTorch 2.11.0+cu128 `[VERIFY]`, scikit-learn, XGBoost) and hardware (NVIDIA L40 `[VERIFY]`).
3. Write Introduction and Related Work after a literature review; make no novelty claim until then.
4. Consider one shared event definition and re-score both datasets.
5. Add figures: score percentile before events, and sensitivity against false alarms per hour.
