# Anticipating freezing of gait in unseen people: a strict event-level evaluation on two wearable-sensor datasets

*Working draft, 2026-12-18. `[VERIFY]` marks items not yet checked against a primary source; `[TODO]` marks missing work. `Source:` lines point to project files and are to be removed before submission. No novelty claim is made until the literature review is complete.*

## Abstract (draft)
**Background.** Anticipating freezing of gait (FoG) in Parkinson's disease could allow cueing before a freeze. Most published work reports window-level accuracy for detecting freezing already under way; event-level performance at a stated false-alarm rate is rarely reported. `[VERIFY with systematic search]`

**Methods.** We evaluated subject-independent anticipation of FoG onset 1, 2 and 3 s ahead from 3 s of wearable inertial data in two public datasets (Daphnet, 10 participants; FoG-STAR, 22 participants), analysed separately. Evaluation was leave-one-subject-out with nested calibration and thresholds, event-level matching under false-alarm caps, and three controls: a chance-alarm comparison, a movement-matched comparison of the pre-event score, and a check of which windows abstention discards. We then tested, with comparison rules fixed in advance, whether richer features, a longer look-back, movement context, a 1-D ConvNeXt with and without pretraining on an independent lower-back dataset, and a sensor-quality gate improved prediction, and whether a "high-risk period" target (freeze within 10-30 s) was more tractable.

**Results.** Window-level scores exceeded prevalence in both datasets. Under caps of 1 false alarm per hour, no model detected more than 2 of 197 Daphnet events or more than 1 of about 90 FoG-STAR events at any horizon, and none differed from chance after correction. Part of the pre-event score rise was explained by movement intensity. None of the attempted improvements raised per-participant AUPRC above the existing models in any pre-specified comparison. Confidence-based abstention at 80% coverage kept only 37-44% (Daphnet) and 56-63% (FoG-STAR) of the pre-FoG windows, against 80% for random withholding. For the 10-30 s risk target, a model beat a movement-only baseline on Daphnet, but the gain did not meet the pre-set confirmation rule (Holm-adjusted p = 0.047 at 10 s, 0.078 at 20 s, 0.19 at 30 s) and was absent on FoG-STAR.

**Conclusion.** With these data and sensors, event-level anticipation of FoG at 1-3 s was not demonstrated at usable false-alarm rates; strict event-level controls changed the conclusion that window-level metrics would suggest. A longer-horizon risk target is a candidate for testing in larger datasets.

## 1. Introduction `[TODO]`
Outline: (1) freezing of gait, its burden and the case for anticipatory cueing; (2) the gap between window-level accuracy and event-level usability; (3) objectives and the two datasets; (4) what is and is not claimed. Write only after the literature review; cite only papers that have been read in full.

## 2. Related work (preliminary, not a systematic review)
Bächlin et al. (2010, *IEEE Trans. Inf. Technol. Biomed.* 14(2):436-446) detected FoG online from on-body accelerometers in ten patients (sensitivity 73.1%, specificity 81.6%). Reches et al. (2020, *Sensors* 20:4474) reported 84.1% window-level sensitivity and 83.4% specificity for *detection* under leave-one-patient-out validation. Borzì et al. (2021, *Sensors* 21:614) reported pre-FoG classification against ordinary gait with leave-one-subject-out validation in 11 patients (sensitivity about 84-86%, specificity about 86%) `[VERIFY: page was read only in part and its body text and abstract differ]`; its negative class was gait only and no false alarms per hour were reported. Lin et al. (2026, *Sensors* 26:1352) and Salomon et al. (2026, *Eur. J. Neurosci.* 63:e70424) evaluated detection (window-level), the latter externally on 12 new participants with a lower-back sensor `[VERIFY both: read only in part]`. The figures from these studies describe detection or a different negative class and are not comparable with the event-level anticipation task here.

**Quick web review, 2026-12-18 (`reports/literature_review_20261218.md`; single reviewer, about eight queries, not systematic).** Reviews describe a small prediction literature (7 of 74 articles in Pardoel et al., 2019, *Sensors* 19:5141) with pre-FoG durations of seconds, mostly 1-5 s (Elbatanouny et al., 2024, *Sensors* 24:3959), and mixed window-level and event-level evaluation with sensitivity and specificity dominating (Pardoel et al., 2019). Gregorčič and Georgiev (2025, *Sensors* 25:5101), reviewing 43 detection studies, note that performance reporting was not standardised and that naturalistic studies performed less consistently. A 2026 preprint (Sukmana et al., arXiv:2603.03651, not peer reviewed as far as seen) predicted FoG on 8 of the 10 Daphnet participants with reinforcement learning and reported mean horizons of about 5 s (up to 8.7 s for one participant); it reported no false alarms per hour and did not discuss leakage or movement. In the parts read, none of these sources reported false alarms per hour for prediction, controlled scores for movement intensity, used abstention, or studied a 10-30 s risk period; this was not found in a limited search and is not evidence that none exists. Several statements above rest on the first part of each page only (the rest was machine-summarised).

`[TODO: systematic database search with a screening log; read in full the candidate prediction papers, including those blocked or seen only in snippets (medRxiv "Freezing Prediction Horizon", Borzì 2021, Salomon 2026, Lin 2026); make no novelty claim until then.]`

## 3. Methods

### 3.1 Study question
Can FoG onset be anticipated 1, 2 or 3 s ahead from 3 s of wearable inertial data, in people not seen in training, at a usable false-alarm rate? Two datasets were analysed separately and never merged.

### 3.2 Datasets
**Daphnet** (Roggen, Plotnik and Hausdorff, 2010, UCI Machine Learning Repository, doi:10.24432/C56K78, CC BY 4.0; Bächlin et al., 2010): 17 recordings from 10 participants, nine accelerometer channels in mg (ankle, thigh, trunk; three axes each), median sampling interval 16 ms. Its non-freeze annotation mixes standing, walking and turning. The audit found 237 FoG bouts.

**FoG-STAR** (Borzì et al., 2026, *Scientific Data* 13:305, doi:10.1038/s41597-026-06645-1; data doi:10.5281/zenodo.17838806, CC BY 4.0) `[VERIFY against the article itself; details taken from the Zenodo record]`: 22 people with Parkinson's disease, 7 tasks (timed up-and-go, standing, walking back and forth, doorway, carrying water, counting, 360-degree turn), 3 sessions, 60 Hz, inertial sensors at both ankles, back and wrist (accelerometer and gyroscope, 24 channels). FoG was labelled by experts from video. The audit found 101 contiguous labelled FoG periods in 16 participants and 356,792 missing sensor cells. We did not independently verify the annotation boundaries.

**Kaggle tlvmc freezing-of-gait data** (Michael J. Fox Foundation and Tel Aviv Sourasky Medical Center competition): used only for pretraining in section 3.8. Lower-back accelerometer, 833 laboratory series (128 Hz, m/s^2) and 91 home series (100 Hz, g) from the labelled training folders; the competition rules permit academic research use and prohibit passing the data to non-participants, so it is not redistributed. Participant overlap with Daphnet cannot be checked.

`Source: reports/combined_dataset_audit_20261128.md, daphnet_audit_20261128.md, fogstar_audit_20261128.md`

### 3.3 Prediction windows
Windows were 3 s long, taken every 1 s, separately for each horizon H. A window was positive if FoG began within H after its end. Windows containing FoG, and windows within 3 s after a FoG period, were excluded. Daphnet windows also had to lie entirely within annotated experiment time. An event was eligible only if at least one candidate window could have predicted it: 197 events at H = 1 and 2 s and 198 at H = 3 s for Daphnet; 89, 91 and 92 for FoG-STAR.

`Source: scripts/build_daphnet_continuous_loso.py, build_fogstar_horizon_manifests.py`

### 3.4 Validation and training
Both datasets used leave-one-subject-out testing with inner subject-grouped cross-validation. Probability calibration (logistic) and alarm thresholds were fitted only on inner out-of-fold predictions. Negative windows were subsampled to at most 3:1 for model fitting; validation and test streams were not subsampled.

| | Daphnet | FoG-STAR |
|---|---|---|
| Outer folds | 10 | 22 |
| Inner folds | one per training subject (9) | 5 grouped |
| Inputs | 120 engineered features; raw 9 x 193 windows for networks | 144 features (mean, SD, RMS, range, median absolute difference, missing fraction for each of 24 channels) |
| Models | logistic regression (LR), random forest (RF), XGBoost, histogram gradient boosting (HGB), 1D-CNN, LSTM, CNN-LSTM | LR, HGB, RF |

The Daphnet networks were trained for 24 epochs with AdamW (learning rate 8e-4, weight decay 1e-4), class-weighted binary cross-entropy and per-channel scaling fitted on the training partition. No hyperparameter search is claimed.

`Source: server_frozen/run_daphnet_nested_loso_corrected_*.py, scripts/run_fogstar_v4_fa_capped_20261212.py`

### 3.5 Alarms, events and operating points
The two pipelines define detection differently, so their results are **not directly comparable**.

| | Daphnet | FoG-STAR |
|---|---|---|
| Alarm merging | positive windows at most 3 s apart | at most 1.5 s apart |
| Detection | alarm episode *starts* in [onset - H, onset] | *any* window in the episode has onset within H |
| Matching | one-to-one | one-to-one |
| False-alarm denominator | hours of candidate-window segments | candidate-anchor hours (also reported per recording wall-clock hour) |

Primary operating points capped false alarms at 0.5, 1 and 2 per hour, maximising event sensitivity on inner predictions. The Daphnet threshold grid had 201 quantiles; FoG-STAR used 300. FoG-STAR also reports the window-F1-maximising threshold as a secondary point.

### 3.6 Controls added after the benchmark results were known (exploratory)
- **Threshold grid (Daphnet, LR):** the 201-quantile grid was compared with every distinct calibrated inner score, reusing the frozen code.
- **Chance comparison:** Daphnet placed each model's number of alarms per recording at random candidate times (20,000 runs, 1 per hour target). FoG-STAR circularly shifted each recording's alarm sequence (5,000 runs), which preserves episode structure.
- **Score rise:** the highest score before each event was ranked against event-free stretches from the same participant (percentile; 50% is chance).
- **Movement matching:** the ranking was repeated against only the stretches closest in movement intensity (standard deviation of acceleration magnitude); 200 stretches for Daphnet, 30 for FoG-STAR. Intervals are 95% bootstrap intervals over participants.
- **Calibration and abstention:** calibrated probabilities were averaged across models. At 90, 80 and 70% coverage, the least certain windows of each participant were withheld, ranked by distance from 0.5 or by between-model disagreement, and compared with random withholding.
- **Task identity (FoG-STAR):** AUROC within each task, and a baseline using only the task's FoG rate in other participants.
- **Cross-dataset transfer:** ankle and trunk/back acceleration magnitude at 60 Hz with identical features; LR and HGB trained within one dataset (leave-one-subject-out) or on all of the other.

`Source: scripts/daphnet_*_20261212.py, fogstar_v4_chance_and_movement_checks_20261212.py, uncertainty_abstention_task_20261214.py, cross_dataset_transfer_20261214.py`

### 3.7 Attempts to improve prediction
For each attempt the comparison was fixed in a script docstring before it was run: per-participant average precision (AUPRC) against the existing models, paired bootstrap over participants (95% intervals), with event sensitivity at 5, 10 and 30 false alarms per hour as secondary (thresholds swept on test data for all methods alike, so these are comparisons, not operating points). The existing models were the frozen 7-model Daphnet ensemble and the FoG-STAR LR+HGB+RF ensemble. One exception: the first movement-conditioned alarm score used percentiles that tied too often and was replaced by robust z-scores before any conclusion was drawn.
- **Richer features:** per sensor, jerk, power in 0.5-3 and 3-8 Hz, freeze index, dominant frequency, spectral entropy, within-window changes, and between-sensor correlations (LR, HGB, RF averaged, one seed).
- **Longer look-back and context:** five preceding 3 s blocks (SD, jerk, freeze index, slopes), then movement context (share of the last 18 s spent moving, time since the last stationary second, count of stationary seconds; FoG-STAR also back-gyroscope turning measures).
- **1-D ConvNeXt:** lower-back channels (vertical, horizontal magnitude, total magnitude), 64 Hz, 3 s windows. Trained either on the target dataset only ("scratch") or after pretraining on the Kaggle data with the same label (15 epochs pretraining, 20 fine-tuning, AdamW, negatives 3:1). One seed instead of the three planned, because training ran on a laptop CPU; this was decided before any result. Uses one sensor against several for the existing models.
- **Movement-conditioned alarms:** each window's score expressed relative to the same participant's earlier windows, either all of them or the 60 closest in movement intensity (causal, label-free).
- **Sensor-quality gate (FoG-STAR):** one sensor at a time corrupted in the raw signal (dropout, flatline, noise, spikes); a rule-based gate with limits learned from training participants flagged windows, and the flagged sensor was set to missing.

`Source: scripts/richer_features_model_20261214.py, long_history_context_20261214.py, pretrain_convnext_20261214.py, movement_conditioned_alarms_20261214.py, fogstar_quality_gate_robustness_20261214.py`

### 3.8 High-risk-period target and confirmation checks
**Target:** a window was positive if a FoG onset fell within W = 10, 20 or 30 s after its end; windows whose next W s ran past the labelled extent of the recording were dropped. **Model:** LR, HGB and RF averaged on the 3 s richer features, the 15 s history and the movement context; leave-one-subject-out; one seed. **Baselines:** logistic regression on the window's movement intensity; FoG-STAR only, the share of positive windows per task among training participants. **Primary comparison:** per-participant AUPRC, model minus movement baseline, six cells (2 datasets x 3 W). **Secondary:** the same restricted to windows with no FoG in the previous 30 s; AUROC; alarm-level sensitivity at 5, 10 and 30 false alarms per hour against the chance level 1 - exp(-rate x W / 3600).

**Confirmation checks (rules fixed beforehand):** exact sign-flip tests with Holm correction over the six cells; a circular-shift null (200 shifts per recording) for alarm-level sensitivity at 10 false alarms per hour; two further seeds with a tougher rival (LR on the trunk's own 3 s gait features). The Daphnet result counted as confirmed only if Holm-adjusted p < 0.05 in at least 2 of 3 cells, the shift-null p < 0.05 in those cells, the sign was the same in all cells for both extra seeds, and the model beat the trunk-feature LR in at least 2 of 3 cells.

`Source: scripts/risk_score_20261215.py, risk_score_checks_20261218.py`

## 4. Results

### 4.1 Window-level discrimination exceeded prevalence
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

### 4.2 Few events were detected under false-alarm caps
**Daphnet, 1 false alarm per hour target.** No model detected more than 2 events: RF 2 of 197 at H = 1 s (5.19 false alarms per hour), HGB 2 of 197 at H = 2 s (0.95), and none of 198 at H = 3 s. Across all targets, 20, 16 and 13 of 210 participant-level operating points exceeded their cap at H = 1, 2 and 3 s.

**FoG-STAR, 1 false alarm per hour target.** Every model detected 0 or 1 events at every horizon. The monitored stream was about 1 anchor-hour (1.5 wall-clock hours), so caps of 0.5, 1 and 2 per hour gave nearly identical operating points.

**FoG-STAR, F1-maximising threshold.** Sensitivity was 26-69%, with about 57-121 false alarms per wall-clock hour.

| H | Events | LR | HGB | RF |
|---|---|---|---|---|
| 1 s | 89 | 27 | 31 | 23 |
| 2 s | 91 | 47 | 47 | 50 |
| 3 s | 92 | 44 | 60 | 63 |

`Source: reports/daphnet_consolidation_20261212.md, outputs/fogstar_v4_fa_capped_20261212T181340/`

Threshold resolution did not explain the Daphnet misses: the exact search reproduced all 90 frozen LR thresholds, found a few extra events on inner data (4 at H = 2 s and 3 at H = 3 s, cap 2 per hour, summed over folds) but none on held-out participants, and even thresholds chosen using the test labels (an upper bound, not a result) detected at most 5 of 197 events at 1 false alarm per hour. `Source: reports/daphnet_lr_threshold_grid_diagnostic_v2_results_20261212.md, daphnet_missed_events_20261212.md`

### 4.3 Comparison with chance
At the 1 per hour target, no Daphnet cell survived correction for 21 tests (smallest p = 0.027), and no FoG-STAR cell differed from chance. At the FoG-STAR F1-maximising threshold, all 9 cells exceeded the shifted-alarm distribution nominally and 7 survived Bonferroni correction over 18 tests (for example HGB at H = 1 s: 31 detections against 11.5 expected, p = 0.0002). These cells operate at false-alarm rates far too high for use.

`Source: reports/daphnet_random_alarm_baseline_20261212.md, fogstar_v4_checks_20261212.md`

### 4.4 Part of the pre-event score rise was movement
| Dataset, model group | Unmatched percentile | Movement-matched | Movement intensity alone |
|---|---|---|---|
| Daphnet, 1D-CNN | 78-83% | 69-75% | 73-74% |
| Daphnet, CNN-LSTM | 73-81% | 61-70% | 73-74% |
| Daphnet, LR/RF/XGBoost/HGB | 74-78% | 58-66% | 73-74% |
| Daphnet, LSTM | 57-68% | 45-54% | 73-74% |
| FoG-STAR, LR/HGB/RF | 61-71% | 54-69% | 62-67% |

Matched intervals lay above 50% at all horizons for the Daphnet 1D-CNN and CNN-LSTM, and in 8 of 9 FoG-STAR cells. These intervals are not corrected for multiple comparisons and rest on 8 (Daphnet) and 15 (FoG-STAR) participants with events.

`Source: reports/daphnet_movement_matched_20261212.md, fogstar_v4_checks_20261212.md`

### 4.5 Attempts to improve prediction did not help
| Attempt | Comparison | Outcome |
|---|---|---|
| Richer 3 s features | per-participant AUPRC vs existing models, 6 cells | no improvement in any cell (Daphnet 0.108-0.209 vs 0.114-0.187; FoG-STAR 0.145-0.218 vs 0.182-0.297); AUROC rose on Daphnet, fell on FoG-STAR; sensitivity at most 12% at 30 false alarms/h |
| 1-D ConvNeXt, scratch or pretrained | same | AUPRC below the existing models in all 6 cells (interval excluded zero in 4); pretraining beat scratch in 1 of 12 cells, uncorrected |
| Longer look-back, then context | same | all 12 paired intervals include zero (Daphnet H = 3 s +0.02 to +0.03, others negative or near zero); sensitivity at most 12% |
| Movement-conditioned alarms | sensitivity at fixed false alarms/h vs raw score | no better than raw; no score above 16% at 30 false alarms/h |
| Sensor-quality gate | AUPRC under injected faults, gated vs ungated | flagged all injected dropout, flatline, noise and 80% of spikes, but also about 25% of clean windows; helped for flatline and noise, not for dropout or spikes; slightly lowered clean AUPRC |

`Source: reports/richer_features_20261214.md, pretrain_convnext_20261214.md, long_history_context_20261214.md, movement_conditioned_alarms_20261214.md, fogstar_quality_gate_robustness_20261214.md`

### 4.6 Calibration and abstention
Overall expected calibration error was small (below 0.02), but this is dominated by the very common negative windows: the Brier score barely improved on predicting the prevalence for everyone (Daphnet, H = 1 s: 0.0126 against 0.0127), and windows before FoG received a mean probability of only 0.02-0.10. Per-participant calibration error reached 0.26.

Abstention lowered the Brier score largely by discarding the windows that mattered. At 80% coverage, confidence-based withholding kept 37-44% (Daphnet) and 56-63% (FoG-STAR) of pre-FoG windows; random withholding keeps 80%. Model disagreement kept more (52-73%) but still fewer than random. A lower selective error therefore did not mean a safer predictor.

### 4.7 Task identity and transfer
Task identity did not explain FoG-STAR ranking: AUROC was 0.71-0.74 overall and 0.71-0.74 within tasks; a task-only baseline did not rank windows above chance (0.38-0.41; values below 0.5 are a known leave-one-out effect). Within-task AUROC at H = 2 s ranged from 0.54 (task 6, counting) to 0.84 (task 1).

| Test set | Training | AUROC, LR | AUROC, HGB |
|---|---|---|---|
| Daphnet | within | 0.78-0.81 | 0.80-0.81 |
| Daphnet | FoG-STAR | 0.47-0.65 | 0.36-0.42 |
| FoG-STAR | within | 0.58-0.59 | 0.53-0.54 |
| FoG-STAR | Daphnet | 0.53-0.58 | 0.52-0.58 |

Means over participants, range over horizons. Transfer to Daphnet lost most or all discrimination. FoG-STAR was weak even within-dataset with these two magnitude signals, so it gives little information about transfer in that direction. Protocols, label definitions, sensor hardware and participants all differ, and this test cannot separate them.

`Source: reports/uncertainty_abstention_task_20261214.md, cross_dataset_transfer_20261214.md`

### 4.8 A 10-30 s risk target: suggestive on Daphnet, not confirmed
On Daphnet the model beat the movement-only baseline in all three cells (per-participant AUPRC 0.41, 0.50, 0.54 against 0.25, 0.35, 0.41; differences +0.13 to +0.16, 95% intervals above zero; prevalence 0.10, 0.16, 0.20). Excluding windows within 30 s of a previous freeze, the difference stayed above zero for W = 10 and 20 but not 30. At 10 false alarms per hour the model caught 17-18% of episodes against 3-8% expected by chance. On FoG-STAR the model did not beat the movement baseline in any cell (AUROC 0.52 at W = 30) and beat the task-only baseline only at W = 10; far fewer windows survived the end-of-recording rule (2,783, 2,045 and 1,442).

The confirmation checks did **not** meet the pre-set rule:
| Check | Result |
|---|---|
| Holm-adjusted p (exact sign-flip, 6 cells), Daphnet W = 10 / 20 / 30 | 0.047 / 0.078 / 0.19 |
| Shift-null p for sensitivity at 10 false alarms/h | 0.005 in all three (real 17-18% vs null 95th percentile 4-7%) |
| Two further seeds | same sign, differences +0.13 to +0.16 |
| Beats trunk-feature LR | W = 10 and 20 (W = 30 interval includes zero) |

With 8 Daphnet participants the smallest possible exact p is 0.0078, so the corrected test could only be passed by a clean sweep at W = 10; the rule was demanding for this sample size, and we did not alter it afterwards. The direction is consistent, but the result is **not confirmed** and no claim is made. A test on the larger Kaggle lower-back data was planned and not carried out.

`Source: reports/risk_score_20261215.md, risk_score_checks_20261218.md`

## 5. Discussion `[draft]`
Under capped event-level evaluation, anticipation of FoG onset 1-3 s ahead was not demonstrated in either dataset, although window-level scores exceeded prevalence in both. Part of the pre-event score rise was movement intensity, and six attempts to improve prediction by richer features, longer history, context, deep models with pretraining, alarm normalisation and sensor gating did not raise per-participant AUPRC above the existing models. The consistency of these failures, with different model families, suggests that the 3 s window of these sensors carries little onset-specific information at the horizons tested, though this is not proven: the datasets are small, events are few, and neither dataset covers the conditions where cueing would be used.

Two methodological points may be useful beyond this study. First, window-level metrics and high-false-alarm sensitivity (FoG-STAR F1-maximising: 23-63 of about 90 events at 57-121 false alarms per hour) suggest more anticipatory ability than the capped evaluation supports. Second, naive abstention reduced error mostly by discarding the rare windows of interest; selective prediction needs to be assessed on those windows specifically. Whether these points are new is not established; the literature review is incomplete.

The risk-period result is the only positive signal and should be read as a hypothesis for larger data, not a finding: it appeared in one dataset, depended on features chosen after earlier looks at the same data, and failed the pre-set correction.

## 6. Limitations
- Small samples and few events; low power to detect small effects. Event and alarm definitions differ between datasets.
- Turning and gait initiation were not directly controlled in the main benchmark and may explain the remaining score rise; context features were added only in the later experiments.
- The random-alarm test for Daphnet does not restrict alarms to walking.
- FoG-STAR was covered by classical models only; deep models were not tested on FoG-STAR except the one-sensor ConvNeXt.
- Uncertainty was assessed only through confidence and model disagreement; no recalibration method was compared.
- Alarm-level comparisons sweep thresholds on test data and are not deployable operating points. The ConvNeXt used one seed and one sensor.
- Several experiments followed earlier looks at the same data, so their features and choices are not independent of those looks.
- Annotation boundaries were not independently verified. No clinical effectiveness is claimed.

## 7. Data and code availability, ethics `[TODO]`
Daphnet and FoG-STAR are public (CC BY 4.0). The Kaggle data is subject to the competition rules and is not redistributed. Verify the ethics statements of the source datasets from their articles. Project scripts and reports are in the repository (publication of the repository is the author's decision).

## 8. To do before submission
1. Verify ethics statements and the FoG-STAR article text (the publisher page needs a login); verify the partly read papers listed in section 2.
2. Record server software versions (Python, PyTorch 2.11.0+cu128 `[VERIFY]`, scikit-learn, XGBoost) and hardware (NVIDIA L40 `[VERIFY]`); local runs used Python 3.11.9, scikit-learn 1.5.1 and PyTorch 2.15.0 (CPU).
3. Write the Introduction and complete the systematic literature review; make no novelty claim until then.
4. Consider one shared event definition and re-score both datasets.
5. Add figures: score percentile before events, sensitivity against false alarms per hour, and the risk-target comparison.
6. Decide whether to test the risk target on the Kaggle lower-back data (needs its subject lists).
