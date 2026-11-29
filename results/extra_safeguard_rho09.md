**Clean validation (selected checkpoint; % except NLL)**

| experiment | seeds | accuracy | macro_f1 | balanced_accuracy | worst_class_recall | nll | ece |
|---|---|---|---|---|---|---|---|
| x_fixed_rho09 | 3 | 93.17 ± 1.44 | 90.07 ± 1.75 | 90.18 ± 1.87 | 18.89 ± 5.09 | 0.34 ± 0.06 | 4.27 ± 0.88 |
| x_rcwaa_rho09 | 3 | 94.31 ± 0.33 | 92.38 ± 0.89 | 92.89 ± 0.42 | 40.56 ± 25.95 | 0.30 ± 0.02 | 3.39 ± 0.13 |
| x_rcwaa_rho09_nosafe | 3 | 94.21 ± 0.51 | 91.93 ± 0.47 | 92.32 ± 0.33 | 36.67 ± 14.53 | 0.30 ± 0.02 | 3.52 ± 0.31 |

**Corruption robustness on validation (%; seen = sev 1-3, held-out = sev 4-5)**

| experiment | seeds | mean_corr_acc_seen | mean_corr_acc_heldout | worst_class_corr_acc_seen | worst_class_corr_acc_heldout | worst_cell_acc_seen | worst_cell_acc_heldout |
|---|---|---|---|---|---|---|---|
| x_fixed_rho09 | 3 | 91.69 ± 1.13 | 85.53 ± 1.04 | 15.93 ± 5.97 | 13.75 ± 4.81 | 9.26 ± 5.48 | 5.00 ± 3.33 |
| x_rcwaa_rho09 | 3 | 92.57 ± 0.27 | 86.55 ± 0.53 | 30.28 ± 16.33 | 14.58 ± 7.72 | 21.11 ± 15.75 | 2.22 ± 2.55 |
| x_rcwaa_rho09_nosafe | 3 | 92.47 ± 0.21 | 86.24 ± 0.17 | 30.83 ± 10.58 | 20.83 ± 3.97 | 18.15 ± 11.88 | 5.56 ± 6.74 |

Training time (min, mean): x_fixed_rho09 5.5, x_rcwaa_rho09 7.5, x_rcwaa_rho09_nosafe 8.3
