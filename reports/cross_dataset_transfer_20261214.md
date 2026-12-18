# Cross-dataset transfer (ankle + trunk acceleration magnitude)
Script `scripts/cross_dataset_transfer_20261214.py`.

| horizon_s | tested_on | model | training | auroc | lift |
|---|---|---|---|---|---|
| 1 | Daphnet | HGB | transfer | 0.364 | 1.058 |
| 1 | Daphnet | HGB | within | 0.81 | 6.805 |
| 1 | Daphnet | LR | transfer | 0.649 | 2.357 |
| 1 | Daphnet | LR | within | 0.809 | 6.855 |
| 1 | FoG-STAR | HGB | transfer | 0.523 | 1.486 |
| 1 | FoG-STAR | HGB | within | 0.525 | 6.43 |
| 1 | FoG-STAR | LR | transfer | 0.575 | 3.952 |
| 1 | FoG-STAR | LR | within | 0.582 | 6.6 |
| 2 | Daphnet | HGB | transfer | 0.417 | 0.871 |
| 2 | Daphnet | HGB | within | 0.797 | 4.78 |
| 2 | Daphnet | LR | transfer | 0.546 | 1.569 |
| 2 | Daphnet | LR | within | 0.788 | 4.474 |
| 2 | FoG-STAR | HGB | transfer | 0.58 | 2.089 |
| 2 | FoG-STAR | HGB | within | 0.543 | 1.63 |
| 2 | FoG-STAR | LR | transfer | 0.551 | 2.051 |
| 2 | FoG-STAR | LR | within | 0.583 | 3.077 |
| 3 | Daphnet | HGB | transfer | 0.361 | 0.819 |
| 3 | Daphnet | HGB | within | 0.795 | 4.324 |
| 3 | Daphnet | LR | transfer | 0.466 | 1.194 |
| 3 | Daphnet | LR | within | 0.779 | 3.699 |
| 3 | FoG-STAR | HGB | transfer | 0.574 | 1.628 |
| 3 | FoG-STAR | HGB | within | 0.53 | 1.961 |
| 3 | FoG-STAR | LR | transfer | 0.531 | 1.604 |
| 3 | FoG-STAR | LR | within | 0.594 | 2.561 |

Means over test subjects with positives. AUROC 0.5 and lift 1 are chance.
