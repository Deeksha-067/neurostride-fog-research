# NeuroStride, explained from the beginning

## 1. What the project is
Parkinson's disease can cause **freezing of gait (FoG)**: a person who wants to walk suddenly cannot move their feet. It causes falls and loss of independence. Cueing (a beat, a vibration, a visual line) can break a freeze, and cueing that fires *just before* a freeze could prevent it. That needs a wearable sensor that can **anticipate** a freeze, in patients it was never trained on.

NeuroStride tests how well that can really be done with public datasets and a strict method.

## 2. Why it matters, and what the gap is
Most published work reports **detection** (spotting a freeze already under way) and quotes window-level accuracy. Anticipation is harder, and a number like "85% sensitivity" says little about use: a wearable that raises a false alarm every minute is unusable. So the useful question is *how many real freezes are caught at a tolerable number of false alarms per hour, for a new person*. In the sources we read, that was rarely reported (not proof that it never is; the review was quick).

## 3. How it was done
- **Data:** Daphnet (10 people, body-worn accelerometers) and FoG-STAR (22 people, ankle/back/wrist accelerometers and gyroscopes), kept separate. Kaggle lower-back data (900+ recordings) used only for pretraining a network, and not redistributed.
- **Windows:** 3 s of signal, one every second. Positive if a freeze starts within 1, 2 or 3 s after the window.
- **Validation:** leave-one-subject-out, with calibration and thresholds learned only from inner cross-validation.
- **Models:** logistic regression, random forests, gradient boosting, XGBoost, 1D-CNN, LSTM, CNN-LSTM (Daphnet); logistic regression, gradient boosting, random forest (FoG-STAR); later a 1-D ConvNeXt.
- **Scoring:** events caught under false-alarm caps; comparison with chance alarms; comparison with movement-matched stretches.

## 4. What happened, step by step
1. **Benchmark.** Window-level scores beat prevalence on both datasets (e.g. FoG-STAR AUPRC 0.19-0.27 at 3 s against prevalence 0.125). But under 1 false alarm per hour, Daphnet models caught at most 2 of 197 events, FoG-STAR models at most 1 of about 90.
2. **Why so few?** Not the threshold grid: an exact search recovered no extra held-out events, and even thresholds chosen *using the test labels* caught at most 5 of 197.
3. **Is it better than chance?** Under correction, not at the 1-per-hour target on either dataset. At high false-alarm settings on FoG-STAR (57-121 per hour) sensitivity looked decent (up to 69%), which is the kind of number that misleads.
4. **Is it just movement?** Partly. People move differently before a freeze, and movement intensity alone ranked windows about as well as the models (Daphnet 73-74%). Matched against similar-movement stretches, the score rise shrank (e.g. 78-83% to 69-75%).
5. **Reliability.** Calibration looked fine overall (error below 0.02) only because negatives are so common. "Abstain when unsure" lowered error by discarding 37-63% of the pre-freeze windows.
6. **Sensor faults.** A rule-based gate flagged every injected dropout, flatline and noise fault but also about a quarter of clean windows, and helped only for flatline and noise.
7. **Transfer.** Training on one dataset and testing on the other lost most or all of the signal.
8. **Attempts to be better.** The feature, look-back and network comparisons had their success rule fixed before running; the alarm rescaling and sensor gate were exploratory:
   - richer frequency/jerk/freeze-index features: no gain;
   - movement-normalised alarms: no gain;
   - 1-D ConvNeXt, with and without Kaggle pretraining (laptop CPU, one seed, one sensor): worse than the original models; pretraining helped in 1 of 12 cells, uncorrected;
   - 15 s look-back plus movement/turning context: no gain.
9. **A different target:** "will a freeze start within 10, 20 or 30 s?" On Daphnet this beat a movement-only baseline (AUPRC 0.41/0.50/0.54 against 0.25/0.35/0.41) and caught 17-18% of freezes at 10 false alarms per hour (chance: 3-8%). On FoG-STAR it did not.
10. **Stricter checks on that result,** rules fixed beforehand: corrected p-values only reached 0.05 at 10 s (0.047, then 0.078 and 0.19); it beat a shifted-alarm null; it was stable across seeds; it beat a trunk-only rival at 10 and 20 s. Verdict: **not confirmed**. With 8 participants the smallest possible p is 0.0078, so the bar was hard to clear.
11. **Literature check** (quick). See section 7.

## 5. What worked and what failed
**Worked:** the strict evaluation changed the conclusion; the movement control and abstention analysis exposed real weaknesses; the risk-period idea gave a consistent but unconfirmed direction; every step is documented and reproducible.
**Failed:** every attempt at a better model. The failures are informative: the four model changes agree, which points to limited information in these sensors at 1-3 s, though the datasets are small.
**Unfinished:** testing the risk target on the Kaggle data (blocked on subject lists), systematic literature review, deep models on FoG-STAR.

## 6. Is it novel, and is it better than others?
**We cannot say that, and the evidence does not support it.**
- *Better:* no. This project did not build a more accurate predictor. Published numbers (for example detection F1 near 0.9, or 5-8 s "prediction horizons") are for different tasks, negative classes and validation, so they cannot be compared with ours. Claiming "better than the rest" would be false.
- *Novel:* event-level false-alarm reporting on these datasets is **not** new (a 2026 preprint, doi:10.21203/rs.3.rs-10686792/v1, reports it). The combination with movement-matched controls, an abstention audit and a pre-set confirmation of a 10-30 s target was not seen. But the search was limited, by one reviewer, several pages were blocked or only partly read, and absence of a hit is not absence of prior work. A systematic search must come first. The defensible claim today is: *a strict, transparent evaluation that shows how much window-level numbers overstate anticipation*.

## 7. What the literature review found (quick, not systematic)
Prediction is a small slice (7 of 74 studies in a 2019 review); warning times are seconds, mostly 1-5 s; evaluation is non-standardised and mixes window- and event-level results; none of the parts we read reported false alarms per hour for prediction. A 2026 reinforcement-learning preprint reports horizons up to 8.7 s on 8 Daphnet participants without false-alarm rates. Details: `reports/literature_review_20261218.md`.

## 8. Why the name "NeuroStride"
It joins *neuro* (Parkinson's is a neurological disease) with *stride* (the unit of walking that freezing interrupts). It was the working name given to the project; the reasoning above is a description of why it fits, not a trademark search. We have not checked whether the name is already used elsewhere (the earlier handover also used "NeuroStride AI"), and no domain, trademark or product claim has been made.

## 9. Honest summary
A well-controlled negative result with one lead: anticipating freezing 1-3 s ahead from these sensors, in new people, at a usable false-alarm rate, was **not** achieved; strict testing shows why window-level scores mislead; a 10-30 s risk target is worth testing on more people. Next: confirm or refute the risk target on larger data, and run a systematic review. The Introduction, figures and a replay demo (`demo/`) are done.
