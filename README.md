# NeuroStride

Detecting and anticipating freezing of gait in Parkinson's disease from wearable sensors, evaluated on people the models have never seen.

![Graphical abstract](assets/graphical_abstract.png)

Freezing of gait is a sudden inability to step forward, and a common cause of falls. A wearable that recognises it could trigger a cue to help the person move again. This project examines how close current sensor data and models come to that, using two public datasets (32 participants) that are kept strictly separate.

## Key results

**Freeze detection on unseen people**

| | Daphnet | FoG-STAR |
|---|---|---|
| Window-level AUROC | 0.91 | 0.87 |
| Freezes caught within 2 s | 32% | 30% |
| Classic freeze index, similar false-alarm rate | 7% | 6% |
| Median delay for caught freezes | 0.6 s | 1.3 s |
| False alarms per hour | 25 | 31 |

The learned detector catches about five times as many freezes as the classic freeze index and performs above chance on both datasets. It does not yet reach the 70% target set before the experiment, so it is a research prototype rather than a usable alarm. [Detector report](reports/fog_detector_20261225.md)

**What the evaluation revealed**

- **Abstention can be unsafe.** Skipping the 20% least confident windows removes 37–63% of the windows that precede a freeze, although the error score improves.
- **Movement explains part of the early-warning signal.** Comparing only stretches with similar movement shrinks the apparent rise in model score before a freeze.
- **Good window scores do not guarantee warnings.** Prediction 1–3 s ahead scored above chance per window, yet caught almost no freezes at one false alarm per hour.
- **A longer horizon is worth testing.** Flagging a freeze within 10–30 s beat a movement-only baseline on Daphnet. With eight participants it did not pass the pre-set significance rule, and it was not seen on FoG-STAR.

## Contribution

The contribution is the evaluation, applied to two datasets:

1. Freezes are counted as events, under a limit on false alarms.
2. Alarms are compared with chance.
3. Pre-freeze scores are compared at matched movement levels.
4. Abstention is judged by which windows it discards.
5. Pass rules for the model upgrades, the confirmation tests and the detector were written before they were run.

A limited literature search did not find items 3 and 4 applied to freezing of gait. This is not a claim of priority. Event-level false-alarm reporting on these datasets already exists in a [2026 preprint](https://doi.org/10.21203/rs.3.rs-10686792/v1). [Search notes](reports/literature_search_20261218.md)

## Demonstration

![Replay of the risk-score model](demo/neurostride_replay.gif)

The animation replays the 10-second risk model on one recorded participant, chosen by median score: 4 of 40 freezes were warned of, with 3 false alarms. A second [interactive replay](demo/detector_demo.html) runs the freeze detector with an audible cue (download the file and open it in a browser).

## Methods

| Dataset | Participants | Sensors |
|---|---|---|
| [Daphnet](https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait) | 10 | ankle, thigh and trunk accelerometers |
| [FoG-STAR](https://zenodo.org/records/17838806) | 22 | ankle, back and wrist accelerometers and gyroscopes |

All testing is leave-one-subject-out. Models include logistic regression, random forests, gradient boosting, XGBoost, CNN, LSTM, CNN-LSTM and a 1-D ConvNeXt pretrained on the [Kaggle freezing-of-gait data](https://www.kaggle.com/competitions/tlvmc-parkinsons-freezing-gait-prediction). Richer features, longer history, movement context and the ConvNeXt did not improve on the original prediction models.

## Limitations

The samples are small, the two datasets define events differently, and some later experiments followed earlier analysis of the same data. All results are retrospective. Nothing here has been clinically validated.

## Repository

| Path | Contents |
|---|---|
| [`paper/`](paper/methods_and_results_draft.md) | manuscript draft and figures |
| [`reports/`](reports) | results for each experiment |
| [`scripts/`](scripts) | code for each experiment |
| [`demo/`](demo) | replays |
| [`PROJECT_EXPLAINED.md`](PROJECT_EXPLAINED.md) | background and design decisions |

To reproduce, use Python 3.11 with scikit-learn and PyTorch, place Daphnet and FoG-STAR in `data/raw/`, and run the scripts. The original Daphnet benchmark was run on a GPU server that is not part of this repository.

Raw data are not redistributed. Both test datasets are published under CC BY 4.0; please cite their authors (Roggen et al. 2010; Bächlin et al. 2010; Borzì et al. 2026).
