# FoG-STAR Window and LOSO Manifest Validation
Date: 2026-11-28
- Raw data read-only; no imputation, scaling, model fitting or training.
- Subjects: 22 | LOSO folds: 22
- FoG event onsets examined: 101
- Observation window: 3 seconds
- Positive target: an event onset at the specified future horizon.
- Observation windows must contain only non-FoG labels and have continuous timestamps.
- Missing sensor values are recorded, not imputed or used to exclude windows.

## Eligible positive event-aligned windows
- Horizon 1s: 92 windows; rejected={'short': 5, 'fog_in_observation': 4, 'gap': 0, 'timestamp': 0}
- Horizon 2s: 89 windows; rejected={'short': 5, 'fog_in_observation': 7, 'gap': 0, 'timestamp': 0}
- Horizon 3s: 85 windows; rejected={'short': 8, 'fog_in_observation': 8, 'gap': 0, 'timestamp': 0}

## Methodological limitations
- These are positive event-aligned candidates, not a balanced training dataset.
- No negative-window sampling policy has been applied.
- Windows from a subject must remain in that subject's held-out fold.
- Any learned preprocessing, feature selection, calibration and thresholds must be fitted on training subjects only.
- Event-level evaluation and false-alarm matching rules must be defined before model evaluation.
- The manifests contain source row references; raw CSV files are unchanged.
