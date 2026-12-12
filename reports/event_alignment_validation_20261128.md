# Event Alignment and Prediction-Opportunity Validation
Date: 2026-11-28
Read-only raw-data validation; no model training.

## FoG-STAR
- Labelled runs detected: 101
- Published/audited expected episodes: 101
- Event count matches: True
- Subject/session/task groups with non-increasing timestamps: 0
- Event subjects: 16
- Event duration seconds: min=0.600, median=5.300, max=108.683
- Events with duration <= 0: 0

### Candidate prediction opportunities
- Horizon 1s, observation 3s: eligible event onsets=92
- Horizon 2s, observation 3s: eligible event onsets=89
- Horizon 3s, observation 3s: eligible event onsets=85

## Daphnet
- Recordings: 17
- Labelled FoG bouts detected: 237
- Previously audited expected bouts: 237
- Event count matches: True
- Event duration seconds: min=0.438, median=5.344, max=40.531

## Interpretation and limitations
- Matching event counts is a consistency check, not independent boundary validation.
- Candidate onset counts are not independent samples and are not model-ready windows.
- Label 0 in Daphnet is outside-experiment data, not ordinary non-FoG activity.
- Subject-independent splits and event-matching rules remain to be specified.
- No imputation, window export, preprocessing, or training performed.
