<p align="center"><a href="assets/graphical_abstract.png"><img src="assets/graphical_abstract.png" alt="Graphical abstract: predicting Parkinson's gait freezing 1 to 3 seconds ahead from wearable sensors, tested on unseen people in two datasets; reliable warning was not achieved" width="100%"></a></p>

> **Research in progress.** An evaluation study, not a product or a clinical tool. No clinical effectiveness is claimed.

**Freezing of gait** is when a person with Parkinson's suddenly cannot step forward. A warning a few seconds early could trigger a cue (a beat, a buzz) to help. NeuroStride asks: *can a wearable give that warning, for someone it has never seen, without constant false alarms?*

**Short answer: not yet.** At 1 to 3 seconds ahead, no model we tested did it at a usable false-alarm rate.

[What is new](#-what-is-distinctive) · [Demo](#-demo) · [Results](#-results) · [Method](#-how-it-was-tested) · [Full explanation](PROJECT_EXPLAINED.md) · [Paper draft](paper/methods_and_results_draft.md)

## ✨ What is distinctive

This project does not offer a better predictor. It offers a **harder, more honest test** of one:

| | What we do | What it revealed |
|---|---|---|
| 🏃 **Movement-matched control** | Compare the pre-freeze score only with stretches of similar movement | Part of the apparent "warning signal" was just movement |
| 🙅 **Abstention audit** | Check *which* windows are lost when the model says "not sure" | It loses many of the windows that matter most |
| 🔒 **Pre-set confirmation** | Write the pass rule before testing the one promising result | The 10-30 s risk signal did **not** pass |
| 📂 **Failures kept** | Report what did not work | Four model upgrades did not beat the original models; alarm rescaling and a sensor-quality gate did not clearly help |

**How new is this?** In our limited search we did not see the first three done for freezing of gait, but that is not proof nobody has. Counting false alarms per freeze episode is **not** new: a [2026 preprint](https://doi.org/10.21203/rs.3.rs-10686792/v1) already reports it on the same two datasets. Details: [database search](reports/literature_search_20261218.md).

## 🎬 Demo

![Replay of a recorded participant](demo/neurostride_replay.gif)

A replay of **recorded** data, not a live device. We show the participant with the median score, not the best one: **40 freezes, 4 warned in advance, 3 false alarms.** Gaps in the score line are times with no prediction (during and just after freezes). [Details](demo/README.md)

**Freeze detector with a sound cue:** we also tried *detecting* a freeze as it starts. It **did not pass** its pre-set mark: 32% (Daphnet) and 30% (FoG-STAR) of freezes caught within 2 s, against 70% required. It does beat chance and the classic freeze index. [Report](reports/fog_detector_20261225.md) · [replay page](demo/detector_demo.html) (download and open in a browser).

## 📊 Results

| Question | Answer |
|---|---|
| Do window-level scores beat chance? | **Yes**, on both datasets |
| Do they become usable warnings? | **No.** At a 1 per hour false-alarm target: at most 2 of 197 (Daphnet) and 1 of about 90 (FoG-STAR) freezes |
| Do bigger or richer models help? | **No.** See Figure 1 |
| Does "abstain when unsure" help? | **No.** 37-63% of pre-freeze windows are lost (random skipping loses 20%) |
| Do models transfer between datasets? | **Poorly** (Daphnet AUROC 0.36-0.65 when trained on FoG-STAR) |
| Is "a freeze within 10-30 s" easier? | **Maybe, unconfirmed.** Daphnet only; corrected p = 0.047 / 0.078 / 0.19 with 8 participants |

![Freezes warned of against false alarms](paper/figures/fig2_events.png)

<details>
<summary><b>More figures</b>: upgrade attempts, risk-period target, abstention</summary>

**Figure 1. Upgrade attempts against the original models**
![Attempted improvements](paper/figures/fig1_attempts.png)

**Figure 3. Risk-period target (not confirmed)**
![Risk-period target](paper/figures/fig3_risk.png)

**Figure 4. What abstention throws away**
![Abstention](paper/figures/fig4_abstention.png)
</details>

## 🧪 How it was tested

1. **New person:** the person tested is never used in training.
2. **Alarm limit:** whole freezes are counted, at 0.5 to 2 false alarms an hour.
3. **Beat chance:** compared with alarms placed or shifted at random.
4. **Not just movement:** compared with stretches where the person moved as much.
5. **Rules first:** pass rules for the four model upgrades and the confirmation checks were written before running them (not for the alarm rescaling or sensor gate).

**Data** (the two test sets are never merged):

| Dataset | People | Sensors | Use |
|---|---|---|---|
| [Daphnet](https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait) (CC BY 4.0) | 10 | ankle, thigh, trunk accelerometers | testing |
| [FoG-STAR](https://zenodo.org/records/17838806) (CC BY 4.0) | 22 | ankles, back, wrist; accelerometer and gyroscope | testing |
| [Kaggle tlvmc](https://www.kaggle.com/competitions/tlvmc-parkinsons-freezing-gait-prediction) | 900+ recordings | lower back | pretraining only; not redistributed |

**Models:** logistic regression, random forest, gradient boosting, XGBoost, 1D-CNN, LSTM, CNN-LSTM, and a 1-D ConvNeXt (FoG-STAR benchmark: the first three classical models).

## ⚠️ Limitations and open work
- Small samples and few freeze events; the two datasets define detections differently.
- Some secondary thresholds were chosen on test data, and later experiments followed earlier looks at the same data.
- Still to do: a systematic literature review, the Kaggle confirmation test, ethics statements.

## 🗂️ Repository

| Path | Contents |
|---|---|
| [`paper/`](paper/methods_and_results_draft.md) | paper draft and figures |
| [`reports/`](reports) | one report per experiment |
| [`scripts/`](scripts) | one script per experiment |
| [`demo/`](demo) | replay animation |
| [`PROJECT_EXPLAINED.md`](PROJECT_EXPLAINED.md) | the whole project from the beginning |

**Reproduce:** Python 3.11, scikit-learn 1.5, PyTorch. Download Daphnet and FoG-STAR into `data/raw/`, then run the scripts in `scripts/`. The original Daphnet benchmark ran on a GPU server that is not included, so a full reproduction from this repository alone is not possible.

**Citing:** unpublished, no licence chosen yet. Please cite the source datasets (Roggen et al. 2010; Bächlin et al. 2010; Borzì et al. 2026).
