# Lower-back ConvNeXt, with and without Kaggle pretraining

Plan fixed in the docstring of `scripts/pretrain_convnext_20261214.py`.

| dataset | H | subjects | baseline | scratch | pretrained | pretrained - baseline (95%) | pretrained - scratch (95%) |
|---|---|---|---|---|---|---|---|
| Daphnet | 1 | 8 | 0.114 | 0.051 | 0.039 | -0.075 [-0.151, -0.018] | -0.012 [-0.037, +0.012] |
| Daphnet | 2 | 8 | 0.165 | 0.144 | 0.159 | -0.006 [-0.063, +0.046] | +0.015 [-0.004, +0.033] |
| Daphnet | 3 | 8 | 0.187 | 0.197 | 0.173 | -0.014 [-0.063, +0.032] | -0.024 [-0.054, +0.010] |
| FoG-STAR | 1 | 15 | 0.182 | 0.055 | 0.056 | -0.125 [-0.192, -0.066] | +0.001 [-0.002, +0.005] |
| FoG-STAR | 2 | 15 | 0.213 | 0.097 | 0.097 | -0.115 [-0.161, -0.069] | +0.001 [-0.002, +0.002] |
| FoG-STAR | 3 | 15 | 0.297 | 0.135 | 0.162 | -0.135 [-0.215, -0.060] | +0.027 [+0.004, +0.052] |

## Reading
- Primary comparison (pretrained minus the existing all-sensor baseline): never above zero. Below zero in 4 of 6 cells (intervals excluding zero: Daphnet H1, all three FoG-STAR); the other two intervals include zero.
- Pretraining added nothing in 5 of 6 cells; FoG-STAR H3 is +0.027 [+0.004, +0.052], one interval of 12 excluding zero, uncorrected for the multiple comparisons.
- Deviations: 1 random seed instead of 3 (laptop CPU), fixed before any result. Uses the lower-back sensor only; baselines use all sensors. Kaggle and Daphnet participants may overlap; this cannot be checked.
- Conclusion: a 1-D ConvNeXt, with or without pretraining on the Kaggle lower-back data, did not beat the existing models.
