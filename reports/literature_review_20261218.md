# Literature review (quick, web-based), 2026-12-18

Protocol: `reports/literature_review_protocol_20261218.md` (written before searching). Single reviewer, web search only, no screening log. This is **not** a systematic review.

## Reading coverage (important)
Page text came through a fetch tool that returned the first ~40,000 characters verbatim and a machine summary of the rest. Claims below rest on verbatim text only; summary-only points are marked *(unverified)* and must not be cited until read in full.

## Papers read (verbatim parts)
| Paper | What it is | Relevant points (verbatim part) |
|---|---|---|
| Pardoel et al., 2019, *Sensors* (PMC6928783) | Review, 74 articles: 68 detection, 7 prediction, 1 both; searched to Apr 2019 | Evaluation mixes window-level (e.g. 3 s windows) and event-level (episode occurrence); sensitivity and specificity dominate; some report false positives as a percentage or count of false detections; no false alarms per hour in the part read; models labelled person-specific or person-independent. Abstract: lack of large datasets and person-specific manifestation are common challenges. *(Unverified, summary only: pre-FoG 1-6 s; leave-one-person-out most common; prediction research preliminary.)* |
| Elbatanouny et al., 2024, *Sensors* 24(12):3959 (PMC11207947) | Meta-analysis, 79 papers 2011-2024 | Prediction "based on the identification of subtle changes in gait parameters that occur seconds before freezing begins"; Table 2 pre-FoG durations mostly 1-5 s; no unified lead-time metric; lists subject-dependent vs subject-independent results side by side (e.g. one 2016 row: accuracy 85% vs 90%, specificity 80% vs 66%); limited explainable AI "a significant gap"; recommends standardised protocols, real-world testing. Leakage, event-level metrics, false alarms per hour, uncertainty or abstention: not seen in the verbatim part. |
| Gregorčič and Georgiev, 2025, *Sensors* 25(16):5101 | PRISMA review of wearable FoG *detection*, 43 included studies, median 17 patients | "Performance reporting was not standardized throughout the studies"; metrics sensitivity, specificity, accuracy, F1, AUC; only nine studies naturalistic, with less consistent performance from noise and unexpected activity; calls for standardisation. Nothing on leakage, event-level metrics, false alarms per hour or abstention in the part read. |
| Sukmana, Bae and Shibata, 2026, arXiv:2603.03651 (preprint, not peer reviewed as far as seen) | FoG prediction as a sequential decision problem (reinforcement learning, DDQN) on Daphnet | 8 of 10 Daphnet participants (reason for excluding two not given); 307 episodes cited; subject-dependent 80:20 split (unclear whether by window or recording) and leave-one-subject-out; mean "prediction horizon" 5.16 s (LOSO), up to 8.72 s for one subject, not above a cited 6.13 s earlier result; missed 31 episodes (LOSO); metrics are horizon and a "misplaced ratio"; **no false alarms per hour or event-level sensitivity**; own limitations: misplacements may cause false alarms; leakage and movement confounds not discussed. |

## Seen in search snippets only, not read (do not cite as evidence)
medRxiv "Freezing Prediction Horizon" (page returned 403; snippet: Macro-F1 stable to about 2.5 s before onset, window vs episode framing); Borzì 2021 (partly read earlier); Lin 2026; Salomon 2026; Torvi 2018 (LSTM, claimed >90% at 5 s, not confirmed); Dvorani 2021 (prediction classifiers worse than detection ones); Waterloo thesis on event-based FoG definitions; WaveFoG and other arXiv preprints that state random splits inflate performance; plantar-pressure closed-loop systems (detection latency 0.26-0.37 s); 2017 pre-FoG pattern study (PMC5557770); Daphnet-based personalised thresholds from anomaly scores.

## Answers to the protocol questions (what was found in this search)
- **Q1 Prediction.** Prediction studies exist but are a small minority (7 of 74 in a 2019 review). Lead times reported are seconds, mostly 1-5 s; the longest horizon in what was read is 8.72 s for a single participant (preprint).
- **Q2 Event-level reporting.** Event-level evaluation exists, mixed with window-level evaluation; **no study read reported false alarms per hour for prediction.** Not found in this search is not proof that none exists.
- **Q3 Validation.** Reviews list subject-dependent and subject-independent results together without standardisation; several preprints (seen, not read) argue random splits inflate results. No FoG-specific quantification found.
- **Q4 Movement confound.** No study read controls FoG detection or prediction scores for movement intensity. Not found.
- **Q5 Abstention and uncertainty.** No FoG work using calibration, abstention or selective prediction found in the search (one thesis recommends post-hoc calibration in passing, seen not read).
- **Q6 Longer horizons.** No study of a 10-30 s risk period found; reported horizons are seconds.
- **Q7 Models.** LSTM, CNN-LSTM, transformers and reinforcement learning on Daphnet are reported; no ConvNeXt or pretrained model on FoG found.

## What this does and does not allow the paper to say
- Can say: in the sources read, evaluation reporting is non-standardised, prediction results are reported as window metrics or lead times, and none reported false alarms per hour for prediction.
- Cannot say: that the paper is the first to do event-level, movement-controlled or abstention analysis. Absence in a quick search of about eight queries does not support "first".
- Needed before any novelty claim: a systematic search with database queries, a screening log, and full reading of the candidate prediction papers (including the medRxiv horizon preprint, the blocked ones, and Borzì 2021 in full).
