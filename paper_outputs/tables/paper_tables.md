# SAQC 2027 Paper Tables (Analytical Energy in RELATIVE UNITS, NOT mJ)

## Table 1: Methodology / Pipeline Comparison
| Pipeline | Validation | Objectives | Sensing Mode | Mean κ | Mean Energy (RELATIVE UNITS, NOT mJ) |
|---|---|---|---|---|---|
| Static Full-Set | 5-Fold Subject-Grouped | Single (Accuracy) | Static (40 feats) | 0.210 ± 0.012 | 29.14 |
| NSGA-II Knee (Nested 5-Fold CV) | Nested 5-Fold Subject-Grouped | Tri-Objective (κ, Arch, Energy) | Static (17.0 feats) | 0.154 ± 0.033 | 22.44 ± 1.28 |
| 3-Tier Dynamic Cascade (h=0.65) | 5-Fold Subject-Grouped | Adaptive + Physical Constraints | Dynamic (T_warm=15s, T_min=5m) | 0.210 ± 0.013 | 27.48 ± 0.37 |

## Table 2: Approach / Method Comparison (5-Fold Mean ± SD)
> Note: `greedy_50pct`, `greedy_75pct`, and `mRMR_50pct` converge to the exact same 19-feature subset (Energy = 8.74 RELATIVE UNITS, NOT mJ).

| Method | #Feats | Energy (RELATIVE UNITS, NOT mJ) | Cohen's κ | Macro-F1 | TST MAE (min) | SE MAE (%) | Comp. Arch. MAE |
|---|---|---|---|---|---|---|---|
| ACC-Only (12 feats) | 12.0 | 2.99 ± 0.00 | 0.164 ± 0.030 | 0.412 ± 0.020 | 72.0 ± 11.8 | 18.10 ± 3.01 | 0.3444 ± 0.0259 |
| Full Set (40 feats) | 40.0 | 29.14 ± 0.00 | 0.210 ± 0.012 | 0.444 ± 0.008 | 73.0 ± 8.8 | 18.44 ± 2.22 | 0.3374 ± 0.0199 |
| Greedy (10% Budget) | 11.0 | 2.89 ± 0.00 | 0.145 ± 0.029 | 0.404 ± 0.017 | 76.4 ± 10.0 | 19.18 ± 2.59 | 0.3621 ± 0.0252 |
| Greedy (25% Budget) | 15.0 | 4.84 ± 0.00 | 0.178 ± 0.031 | 0.421 ± 0.016 | 75.1 ± 14.7 | 18.90 ± 3.57 | 0.3568 ± 0.0332 |
| Greedy (50% Budget) | 19.0 | 8.74 ± 0.00 | 0.203 ± 0.025 | 0.439 ± 0.015 | 72.0 ± 14.2 | 18.16 ± 3.70 | 0.3394 ± 0.0307 |
| Greedy (75% Budget, same as 50%) | 19.0 | 8.74 ± 0.00 | 0.203 ± 0.025 | 0.439 ± 0.015 | 72.0 ± 14.2 | 18.16 ± 3.70 | 0.3394 ± 0.0307 |
| mRMR (10% Budget) | 10.0 | 2.89 ± 0.00 | 0.155 ± 0.035 | 0.406 ± 0.021 | 75.5 ± 11.1 | 18.94 ± 2.83 | 0.3570 ± 0.0276 |
| mRMR (25% Budget) | 9.0 | 7.24 ± 0.00 | 0.182 ± 0.025 | 0.425 ± 0.011 | 74.2 ± 11.7 | 18.69 ± 3.16 | 0.3538 ± 0.0499 |
| mRMR / Greedy (50% Budget) | 19.0 | 8.74 ± 0.00 | 0.203 ± 0.025 | 0.439 ± 0.015 | 72.0 ± 14.2 | 18.16 ± 3.70 | 0.3394 ± 0.0307 |
| mRMR (75% Budget) | 13.8 | 21.84 ± 0.00 | 0.193 ± 0.028 | 0.433 ± 0.013 | 77.0 ± 11.8 | 19.37 ± 2.96 | 0.3534 ± 0.0259 |
| Majority Class | 0.0 | 0.00 ± 0.00 | 0.000 ± 0.000 | 0.261 ± 0.002 | 100.6 ± 3.0 | 25.34 ± 0.93 | 0.3765 ± 0.0094 |
| PPG-Only (20 feats) | 20.0 | 19.75 ± 0.00 | 0.141 ± 0.032 | 0.399 ± 0.026 | 81.6 ± 4.8 | 20.49 ± 1.48 | 0.4385 ± 0.0330 |
| Random (10% Budget) | 10.6 | 2.89 ± 0.01 | 0.154 ± 0.028 | 0.409 ± 0.016 | 70.2 ± 10.9 | 17.63 ± 2.65 | 0.3549 ± 0.0215 |
| Random (25% Budget) | 14.6 | 6.96 ± 0.16 | 0.169 ± 0.020 | 0.418 ± 0.014 | 73.6 ± 17.3 | 18.60 ± 4.54 | 0.3654 ± 0.0355 |
| Random (50% Budget) | 16.0 | 9.72 ± 2.20 | 0.183 ± 0.034 | 0.428 ± 0.024 | 71.7 ± 14.2 | 18.11 ± 3.70 | 0.3604 ± 0.0553 |
| Random (75% Budget) | 16.8 | 21.83 ± 0.01 | 0.157 ± 0.022 | 0.414 ± 0.013 | 79.4 ± 15.4 | 20.02 ± 3.70 | 0.4020 ± 0.0363 |
| NSGA-II (Low-E, Outer) | 19 | 20.18 | 0.186 | 0.416 | 80.2 | 19.69 | 0.3918 |
| NSGA-II (Mid-E, Outer) | 22 | 23.53 | 0.216 | 0.435 | 74.6 | 18.51 | 0.3453 |
| NSGA-II (High-κ, Outer) | 23 | 27.53 | 0.163 | 0.403 | 71.5 | 17.54 | 0.3499 |
| NSGA-II Knee (Nested 5-Fold) | 17.0 | 22.44 ± 1.28 | 0.154 ± 0.033 | 0.404 ± 0.023 | 79.4 ± 14.4 | 20.02 ± 3.59 | 0.3778 ± 0.0312 |
| 3-Tier Cascade (h=0.55) | Dynamic | 28.06 ± 0.24 | 0.210 ± 0.012 | 0.444 ± 0.008 | 73.2 ± 9.0 | 18.49 ± 2.25 | 0.3376 ± 0.0195 |
| 3-Tier Cascade (h=0.65) | Dynamic | 27.48 ± 0.37 | 0.210 ± 0.013 | 0.443 ± 0.009 | 73.8 ± 9.3 | 18.62 ± 2.34 | 0.3388 ± 0.0201 |
| 3-Tier Cascade (h=0.75) | Dynamic | 26.30 ± 0.71 | 0.208 ± 0.015 | 0.442 ± 0.010 | 74.7 ± 10.1 | 18.84 ± 2.57 | 0.3409 ± 0.0214 |

## Table 3: Temporal Context & Final Additions (5-Fold Mean ± SD, Energy in RELATIVE UNITS, NOT mJ)
| Configuration | Prediction Context | Energy (RELATIVE UNITS, NOT mJ) | Cohen's κ | Macro-F1 | TST MAE (min) | Comp. Arch. MAE |
|---|---|---|---|---|---|---|
| ACC Activity-Only (7 feats) | Per-Epoch | 1.75 | 0.153 ± 0.021 | 0.414 ± 0.012 | 53.8 ± 4.7 | 0.3768 ± 0.0181 |
| ACC Activity-Only (7 feats) | 5-Epoch Temporal | 1.75 | 0.179 ± 0.023 | 0.430 ± 0.013 | 61.7 ± 3.5 | 0.3597 ± 0.0183 |
| ACC-Only (12 feats) | Per-Epoch | 2.99 | 0.164 ± 0.030 | 0.412 ± 0.020 | 72.0 ± 11.8 | 0.3444 ± 0.0259 |
| ACC-Only (12 feats) | 5-Epoch Temporal | 2.99 | 0.189 ± 0.035 | 0.422 ± 0.023 | 80.4 ± 14.5 | 0.3438 ± 0.0282 |
| Full Set (40 feats) | Per-Epoch | 29.14 | 0.210 ± 0.012 | 0.444 ± 0.008 | 73.0 ± 8.8 | 0.3374 ± 0.0199 |
| Full Set (40 feats) | 5-Epoch Temporal | 29.14 | 0.233 ± 0.015 | 0.452 ± 0.012 | 79.6 ± 8.7 | 0.3618 ± 0.0451 |
| Greedy (50% Budget) | Per-Epoch | 8.74 | 0.203 ± 0.025 | 0.439 ± 0.015 | 72.0 ± 14.2 | 0.3394 ± 0.0307 |
| Greedy (50% Budget) | 5-Epoch Temporal | 8.74 | 0.225 ± 0.031 | 0.448 ± 0.020 | 77.1 ± 17.1 | 0.3383 ± 0.0429 |
| NSGA-II Knee (Nested 5-Fold) | Per-Epoch | 22.44 | 0.154 ± 0.033 | 0.404 ± 0.023 | 79.4 ± 14.4 | 0.3778 ± 0.0312 |
| NSGA-II Knee (Nested 5-Fold) | 5-Epoch Temporal | 22.44 | 0.176 ± 0.044 | 0.412 ± 0.029 | 87.9 ± 16.3 | 0.3862 ± 0.0546 |

## Table 4: Cascade Threshold Sweep & Constraint Ablations (5-Fold Mean ± SD, Energy in RELATIVE UNITS, NOT mJ)
| Ablation / Sweep | Energy (RELATIVE UNITS, NOT mJ) | Cohen's κ | TST MAE (min) | Comp. Arch. MAE |
|---|---|---|---|---|
| ablation_no_dwell | 25.65 ± 0.77 | 0.210 ± 0.015 | 74.6 ± 9.7 | 0.3413 ± 0.0205 |
| ablation_no_sqi_fallback | 27.50 ± 0.34 | 0.210 ± 0.013 | 73.8 ± 9.3 | 0.3389 ± 0.0201 |
| ablation_no_warmup | 27.26 ± 0.47 | 0.210 ± 0.013 | 73.8 ± 9.3 | 0.3388 ± 0.0201 |
| sweep_h45 | 28.36 ± 0.19 | 0.210 ± 0.012 | 73.2 ± 9.0 | 0.3377 ± 0.0200 |
| sweep_h55 | 28.06 ± 0.24 | 0.210 ± 0.012 | 73.2 ± 9.0 | 0.3376 ± 0.0195 |
| sweep_h65_full | 27.48 ± 0.37 | 0.210 ± 0.013 | 73.8 ± 9.3 | 0.3388 ± 0.0201 |
| sweep_h75 | 26.30 ± 0.71 | 0.208 ± 0.015 | 74.7 ± 10.1 | 0.3409 ± 0.0214 |
| sweep_h85 | 23.49 ± 0.91 | 0.205 ± 0.018 | 75.8 ± 10.0 | 0.3421 ± 0.0205 |
