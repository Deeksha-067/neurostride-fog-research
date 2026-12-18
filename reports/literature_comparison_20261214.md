# FoG prediction and detection: what others did (quick search, 2026-12-14)

Not a systematic review. Several pages were blocked (Wiley, Royal Society, PubMed, BJMAS, polito), so their studies are not assessed.

| Study | Task | Data | Model, validation | Reported | Caveat |
|---|---|---|---|---|---|
| [Borzì et al. 2021](https://www.mdpi.com/1424-8220/21/2/614) | pre-FoG vs gait | 11 people, one walking test, shin gyroscopes | SVM, leave-one-subject-out | sensitivity 84-86%, specificity 86% | Only gait as the negative class; no false alarms per hour; body text also gives 66-68% sensitivity (partly read) |
| [Lin et al. 2026](https://www.mdpi.com/1424-8220/26/4/1352) | detection | Daphnet + 35-person home set | TCN, leave-one-subject-out | Daphnet F1 0.9999; home F1 0.55 | Near-perfect Daphnet score is unexplained (partly read) |
| [Salomon et al. 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC12884249/) | detection | Kaggle winners tested on 12 new people, lower back | five competition models | F1 up to 0.75, AUC up to 0.81 | thresholds appear chosen on test data |
| [Brederecke 2023](https://arxiv.org/abs/2307.03475) | detection | Kaggle competition | 1D-CNN | mAP 0.356 (8th of 1379) | abstract only read |
| [Biswas et al. 2026](https://arxiv.org/abs/2609.09826) | effectively detection | 35 people, video + IMU | cross-modal distillation | event F1 0.69 | split not stated |

## Compared with this project
- Already benchmarked on Daphnet: logistic regression, random forest, HistGradientBoosting, XGBoost, 1D-CNN, LSTM, CNN-LSTM.
- None of the pages read reported event-level prediction with false alarms per hour, so their numbers are not comparable with ours.
- No ConvNeXt FoG paper turned up in the search.

## Options to improve
1. **Pretrain on the Kaggle FoG data, then adapt** (lower-back accelerometer, shared with both datasets). Addresses the main limit, few participants. Needs the user to download it under its rules. Licence and label suitability not yet checked.
2. **Newer architectures (1D ConvNeXt, TCN, transformer)** on the GPU server. Cheap to try; with 10-22 people a gain is doubtful.
3. **Personalise** using each person's earlier recordings. May help, but changes the question from unseen to known people.
