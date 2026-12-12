# FoG-STAR Dataset Audit
Status: Preliminary read-only audit
Date: 2026-11-28

- Rows: 329,027
- Subjects: 22
- Sessions: 3
- Tasks: 7
- Sampling interval: 0.01667 seconds (approximately 60 Hz)
- FoG-positive rows: 64,327
- Non-FoG rows: 264,700
- Contiguous events within subject/session/task groups: 101
- Subject/session/task groups: 106
- Subjects with FoG labels: 16 of 22
- Events shorter than 0.5 seconds: 0
- Longest contiguous event: 108.68 seconds
- Sensor missing cells: 356,792
- Clinical records: 22; missing cells: 4
- FoG and severity labels internally consistent in the audited rows.

## Research limitations
Event counts are contiguous labelled periods, not yet verified clinical episodes.
Confirm annotation semantics, event boundaries, sensor missingness and task protocols.
No preprocessing, window generation or model training has been performed.
Raw data remains unchanged.
