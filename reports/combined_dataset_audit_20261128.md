# Combined Parkinson's FoG Dataset Audit
Date: 2026-11-28
Scope: Read-only; no preprocessing or training.

## Daphnet
- Files: 17 | Rows: 1,917,887 | Columns/file: 11
- Annotation counts: {0: 777052, 1: 1030050, 2: 110785}
- Missing cells: 0
- Median timestamp interval: 16.0 ms
- Contiguous FoG bouts: 237
- Bout lengths (samples): min=28, median=342, max=2594

## FoG-STAR
- Sensor shape: (329027, 31) | Subjects: 22 | Sessions: 3 | Tasks: 7
- Clinical shape: (22, 10) | Duplicate clinical subjects: 0
- FoG counts: {0: 264700, 1: 64327}
- Severity counts: {0: 264700, 1: 5996, 2: 13976, 3: 44355}
- Clinical missing cells: 4
- Sensor missing cells: 356792
- Rows with any sensor missing: 50193
- Rows with all 24 sensor channels missing: 0
- Sensor/clinical subject IDs match: True

### Missingness by location and FoG label
- ankleL: 0=3.38% | 1=2.02%
- ankleR: 0=4.30% | 1=0.00%
- back: 0=7.72% | 1=8.66%
- wrist: 0=3.75% | 1=2.95%

### Task distribution
- Task 1: FoG=9.4% | missing=2.3%,1.7%,6.2%,4.4%
- Task 2: FoG=0.0% | missing=0.0%,0.0%,0.0%,0.0%
- Task 3: FoG=15.0% | missing=5.6%,8.0%,9.5%,0.0%
- Task 4: FoG=16.2% | missing=2.1%,2.1%,7.4%,7.9%
- Task 5: FoG=3.4% | missing=0.0%,0.0%,0.0%,0.0%
- Task 6: FoG=8.5% | missing=5.0%,5.0%,9.0%,0.0%
- Task 7: FoG=53.2% | missing=3.5%,4.7%,11.5%,2.4%

### Subject/task coverage
- Subjects with FoG: 16/22
- Subject-task groups: 97 | FoG-positive groups: 47
- Subjects with FoG in one task: 3
- Subjects with FoG in 2+ tasks: 13
- FoG-positive groups by task: {1: 9, 3: 8, 4: 11, 5: 1, 6: 7, 7: 11}
- Contiguous labelled FoG runs: 101
- Run lengths (samples): min=36, median=318, max=6521
- Median positive timestamp interval: 0.01667 s
- Non-increasing timestamp steps within groups: 0
- Duplicate timestamps within groups: 0
- FoG/severity contradictions: 0
- Unknown FoG labels: 0

### Subjects affected by sensor missingness
- ankleL: 3/22 subjects
- ankleR: 5/22 subjects
- back: 7/22 subjects
- wrist: 5/22 subjects

## Interpretation limits
- Contiguous label runs are not yet verified clinical FoG episodes.
- Task-dependent label prevalence requires task-aware evaluation.
- Missingness may be informative; no imputation or channel exclusion is justified yet.
- Subject-independent split and target/horizon definitions remain to be locked.
- No windows, preprocessing, model training, or raw-data modification performed.
