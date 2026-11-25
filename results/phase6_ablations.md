**Clean validation (selected checkpoint; % except NLL)**

| experiment | seeds | accuracy | macro_f1 | balanced_accuracy | worst_class_recall | nll | ece |
|---|---|---|---|---|---|---|---|
| rcwaa | 3 | 93.21 ± 0.87 | 89.53 ± 2.20 | 89.48 ± 2.02 | 27.78 ± 18.36 | 0.35 ± 0.04 | 3.94 ± 0.50 |
| abl_no_class | 3 | 93.30 ± 1.12 | 90.52 ± 1.18 | 90.62 ± 1.44 | 26.67 ± 18.56 | 0.31 ± 0.05 | 4.00 ± 0.63 |
| abl_no_adapt | 3 | 94.18 ± 0.30 | 90.73 ± 1.74 | 91.03 ± 1.09 | 27.78 ± 25.46 | 0.26 ± 0.04 | 3.00 ± 0.35 |
| abl_no_safeguard | 3 | 93.21 ± 0.87 | 89.53 ± 2.20 | 89.48 ± 2.02 | 27.78 ± 18.36 | 0.35 ± 0.04 | 3.94 ± 0.50 |

**Corruption robustness on validation (%; seen = sev 1-3, held-out = sev 4-5)**

| experiment | seeds | mean_corr_acc_seen | mean_corr_acc_heldout | worst_class_corr_acc_seen | worst_class_corr_acc_heldout | worst_cell_acc_seen | worst_cell_acc_heldout |
|---|---|---|---|---|---|---|---|
| rcwaa | 3 | 91.35 ± 0.78 | 84.56 ± 0.92 | 12.59 ± 11.30 | 9.86 ± 10.23 | 5.93 ± 7.56 | 4.44 ± 7.70 |
| abl_no_class | 3 | 91.42 ± 0.90 | 84.77 ± 1.43 | 22.59 ± 15.62 | 15.83 ± 5.83 | 15.93 ± 12.78 | 5.56 ± 1.92 |
| abl_no_adapt | 3 | 91.46 ± 0.45 | 83.52 ± 2.00 | 18.52 ± 16.35 | 13.19 ± 9.87 | 8.52 ± 8.49 | 2.78 ± 2.55 |
| abl_no_safeguard | 3 | 91.35 ± 0.78 | 84.56 ± 0.92 | 12.59 ± 11.30 | 9.86 ± 10.23 | 5.93 ± 7.56 | 4.44 ± 7.70 |

Training time (min, mean): rcwaa 7.0, abl_no_class 6.9, abl_no_adapt 7.1, abl_no_safeguard 7.0
