# Daphnet Dataset Audit

Status: PRELIMINARY READ-ONLY AUDIT
Date: 2026-11-28

## Verified dataset
- Recording files: 17
- Total samples: 1,917,887
- Columns per recording: 11
- Format and missing-value errors: 0
- Annotation values: 0, 1, 2
- Annotation counts:
  - 0: 777,052
  - 1: 1,030,050
  - 2 (FoG): 110,785

## Temporal audit
- Median sampling interval: 16 ms
- Approximate sampling frequency: 62.5 Hz
- Contiguous FoG bouts: 237
- Bout length in samples: minimum 28, median 342, maximum 2,594
- Approximate bout duration: 0.448?41.504 seconds

## Research cautions
- Confirm annotation semantics against the dataset documentation.
- Validate event boundaries and timestamp continuity per recording.
- Define prediction horizons and event matching before window generation.
- Keep recordings and subjects separated during validation.
- No preprocessing or model training has been performed.

This report records audit observations, not model performance or clinical evidence.
