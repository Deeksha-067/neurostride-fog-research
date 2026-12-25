# Freeze detection on unseen people: did not pass

Script `scripts/fog_detector_20261225.py`; rules fixed in its docstring. Pass mark (per dataset): at least 70% of freezes caught within 2 s, at most 30 false alarms per hour, and above the 95th percentile of time-shifted alarms. Thresholds were chosen on training participants only.

| Dataset | Method | Freezes caught | False alarms/h | Median delay (s) | Alarm on, share of non-freeze time | Chance (95th) | Pass |
|---|---|---|---|---|---|---|---|
| Daphnet | model | 77/237 (32%) | 24.7 | 0.61 | 1.6% | 11% | **No** |
| Daphnet | freeze index | 16/237 (7%) | 28.5 | 1.16 | 1.9% | 7% | No |
| FoG-STAR | model | 30/101 (30%) | 30.6 | 1.25 | 2.1% | 23% | **No** |
| FoG-STAR | freeze index | 6/101 (6%) | 24.7 | 1.30 | 1.8% | 13% | No |

The model beats chance and the freeze-index baseline on both datasets, but is far below 70%. Per-participant median catch rate: 23% (Daphnet), 19% (FoG-STAR). The median delay covers only freezes that were caught.

## Exploratory, after the result (thresholds swept on test data; not a pass)
Mean per-participant window AUROC: 0.91 (Daphnet), 0.87 (FoG-STAR).

| False-alarm limit/h | Daphnet caught | alarm on | FoG-STAR caught | alarm on |
|---|---|---|---|---|
| 30 | 35% | 1.8% | 22% | 1.6% |
| 60 | 73% | 5.4% | 49% | 4.0% |
| 120 | 100% (artefact) | 87% | 78% | 12% |
| 240 | 100% (artefact) | 87% | 100% (artefact) | 85% |

"Artefact": with alarms merged across 3 s gaps, a very low threshold leaves the alarm almost always on, which counts as catching everything with few alarm starts. The metric must always be read with the time the alarm is on.
