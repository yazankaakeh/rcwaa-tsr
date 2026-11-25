**Clean validation (selected checkpoint; % except NLL)**

| experiment | seeds | accuracy | macro_f1 | balanced_accuracy | worst_class_recall | nll | ece |
|---|---|---|---|---|---|---|---|
| rcwaa | 3 | 85.98 ± 1.29 | 79.38 ± 2.92 | 79.50 ± 3.27 | 1.11 ± 1.92 | 0.71 ± 0.05 | 8.93 ± 1.16 |
| abl_no_class | 3 | 85.12 ± 0.51 | 79.49 ± 1.26 | 80.08 ± 1.06 | 8.89 ± 6.94 | 0.74 ± 0.05 | 9.73 ± 0.57 |
| abl_no_adapt | 3 | 85.39 ± 0.71 | 78.61 ± 0.57 | 78.99 ± 0.76 | 5.56 ± 6.94 | 0.77 ± 0.08 | 9.46 ± 0.49 |
| abl_no_safeguard | 3 | 85.98 ± 1.29 | 79.38 ± 2.92 | 79.50 ± 3.27 | 1.11 ± 1.92 | 0.71 ± 0.05 | 8.93 ± 1.16 |

**Corruption robustness on validation (%; seen = sev 1-3, held-out = sev 4-5)**

| experiment | seeds | mean_corr_acc_seen | mean_corr_acc_heldout | worst_class_corr_acc_seen | worst_class_corr_acc_heldout | worst_cell_acc_seen | worst_cell_acc_heldout |
|---|---|---|---|---|---|---|---|
| rcwaa | 3 | 83.38 ± 0.91 | 75.27 ± 1.04 | 5.19 ± 2.25 | 2.92 ± 1.82 | 0.74 ± 1.28 | 0.00 ± 0.00 |
| abl_no_class | 3 | 82.77 ± 0.66 | 74.65 ± 0.76 | 6.11 ± 4.11 | 2.36 ± 1.05 | 2.59 ± 1.28 | 0.00 ± 0.00 |
| abl_no_adapt | 3 | 82.89 ± 0.75 | 75.20 ± 0.80 | 3.70 ± 3.31 | 1.39 ± 1.05 | 1.48 ± 1.70 | 0.00 ± 0.00 |
| abl_no_safeguard | 3 | 83.38 ± 0.91 | 75.27 ± 1.04 | 5.19 ± 2.25 | 2.92 ± 1.82 | 0.74 ± 1.28 | 0.00 ± 0.00 |

Training time (min, mean): rcwaa 5.7, abl_no_class 5.6, abl_no_adapt 5.7, abl_no_safeguard 5.7
