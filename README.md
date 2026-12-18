# NeuroStride: anticipating freezing of gait, tested strictly

**Status: research in progress (draft paper, 2026-12-18). This is an evaluation study, not a product and not a clinical tool. No clinical effectiveness is claimed and there is no deployable app.**

NeuroStride asks one question about Parkinson's disease: *can a wearable motion sensor warn that a "freezing of gait" (the sudden, involuntary stop of walking) is about to start, in a person the model has never seen, without raising too many false alarms?*

The honest answer so far: **not at 1-3 seconds ahead, and not at a usable false-alarm rate.** The project's main contribution is the strict way of testing this, and a transparent record of what failed.

## Demo
![Replay of a recorded participant](demo/neurostride_replay.gif)

A replay of **recorded** data, not a live device. The participant has the median score (not the best): of 40 freezes, 4 were warned of in advance, with 3 false alarms. Gaps in the score line are stretches with no prediction window (during and just after freezes). Details: [demo/README.md](demo/README.md).

## Figures
![Attempted improvements](paper/figures/fig1_attempts.png)
![Freezes warned of against false alarms](paper/figures/fig2_events.png)
![Risk-period target](paper/figures/fig3_risk.png)
![Abstention](paper/figures/fig4_abstention.png)

## Results at a glance
| Question | Answer |
|---|---|
| Do window-level scores beat chance? | Yes, on both datasets (the usual kind of number that looks good). |
| Do they turn into usable warnings? | No. At 1 false alarm per hour, no model detected more than 2 of 197 Daphnet events or more than 1 of about 90 FoG-STAR events. |
| Is some of the signal just "the person is moving"? | Yes. Matching on movement intensity removed part of the score rise. |
| Did better models help (richer features, longer history, context, 1-D ConvNeXt with pretraining on 900+ Kaggle recordings, movement-normalised alarms, sensor-quality gating)? | No. None beat the original models on the comparison fixed in advance. |
| Does "abstain when unsure" make it safer? | No. It threw away 37-63% of the windows just before a freeze (random withholding keeps 80%). |
| Do models transfer between the two datasets? | Poorly (Daphnet AUROC fell to 0.36-0.65 when trained on FoG-STAR). |
| Is a longer target ("freeze within 10-30 s") easier? | Suggestive on Daphnet only (beats a movement-only baseline), **not confirmed** (Holm-adjusted p = 0.047 / 0.078 / 0.19; 8 participants) and absent on FoG-STAR. |

## Datasets (never merged)
- **Daphnet** (UCI, CC BY 4.0): 10 participants, 9 accelerometer channels (ankle, thigh, trunk), 237 freeze bouts.
- **FoG-STAR** (Zenodo, CC BY 4.0): 22 participants, 7 tasks, 24 channels (ankles, back, wrist; accelerometer and gyroscope), 101 labelled freeze periods.
- **Kaggle tlvmc** (lower-back sensor, 900+ recordings): used only to pretrain a network. Competition rules allow academic research but forbid redistribution, so **it is not in this repository**.

## How it is tested (the actual contribution)
1. **Leave-one-subject-out** testing: the person being tested is never seen in training; calibration and alarm thresholds come only from inner cross-validation.
2. **Event-level scoring under a false-alarm cap** (0.5, 1, 2 per hour), not just per-window accuracy.
3. **Chance comparison:** the same number of alarms placed at random (Daphnet) or the real alarms circularly shifted in time (FoG-STAR).
4. **Movement-matched control:** does the score still rise before a freeze when compared only with stretches of similar movement?
5. **Pre-registered comparisons:** for every improvement attempt, the success rule (per-participant AUPRC, paired bootstrap, corrections for multiple tests) was written into the script before it was run.

## What we did, in order
1. **Benchmark.** Daphnet: 7 models (logistic regression, random forest, XGBoost, histogram gradient boosting, 1D-CNN, LSTM, CNN-LSTM). FoG-STAR: 3 classical models. Horizons 1, 2, 3 s.
2. **Diagnostics.** Exact threshold search, missed-event analysis, chance test, movement-matched test (reports `*_20261212`).
3. **Reliability and sensors.** Calibration and abstention, task identity, a sensor-quality gate with injected faults, cross-dataset transfer (`*_20261214`).
4. **Tries to improve.** Richer frequency/jerk/freeze-index features; movement-conditioned alarms; 1-D ConvNeXt from scratch and after Kaggle pretraining; 15 s look-back plus movement and turning context.
5. **New target.** "Freeze within 10, 20 or 30 s" as a risk period, then stricter confirmation checks.
6. **Literature search** (web and Europe PMC, not systematic) and the paper draft, figures and demo.

## What worked and what did not
- **Worked:** the strict testing method; it changed the conclusion that window-level numbers suggest. Movement control and abstention analysis exposed real weaknesses. The risk-period idea is a lead worth a larger test.
- **Did not work:** every attempt to build a better predictor. Six different approaches agree, which suggests the limit is in what these sensors show before a freeze (not proven: the datasets are small).
- **Not done:** the planned test of the risk target on the Kaggle data (needs its subject lists), a systematic literature review, GPU-server deep models on FoG-STAR.

## Is it novel or better than other work?
**Not established.** Results here are not comparable with published numbers (different task, negative class, validation and metrics). A database search found a 2026 preprint that already reports event-level false-alarm rates on Daphnet and FoG-STAR, so that part is not new. The search was one database and one reviewer. See `reports/literature_search_20261218.md`. Calling this "better than the rest" would be unsupported.

## Repository map
- `paper/methods_and_results_draft.md`: full draft (abstract, related work, methods, results, discussion, limitations, to-do).
- `demo/`: replay animation. `paper/figures/`: figures (`scripts/make_figures_demo.py`).
- `reports/`: one report per experiment, with CSV outputs. `PROJECT_STATUS.md`: running log.
- `scripts/`: one timestamped script per experiment (success rules in each docstring).
- Not included: raw data, trained weights, personal files.

## Reproducing
Python 3.11, scikit-learn 1.5, PyTorch (CPU) for the ConvNeXt. Download Daphnet and FoG-STAR yourself into `data/raw/` (see paper section 3.2), then run the scripts in `scripts/` in the order of the reports. The frozen Daphnet benchmark was produced on a GPU server (not included).

## Limitations
Small samples and few events; event definitions differ between datasets; thresholds in secondary analyses swept on test data; several experiments followed earlier looks at the same data; annotation boundaries not independently verified.

## Citing and licence
No licence has been chosen yet and the paper is unpublished; cite the source datasets (Roggen et al. 2010; Bächlin et al. 2010; Borzì et al. 2026).
