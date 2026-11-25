**Clean validation (selected checkpoint; % except NLL)**

| experiment | seeds | accuracy | macro_f1 | balanced_accuracy | worst_class_recall | nll | ece |
|---|---|---|---|---|---|---|---|
| baseline_noaug | 3 | 81.62 ± 0.95 | 73.31 ± 1.50 | 73.82 ± 1.42 | 0.00 ± 0.00 | 1.09 ± 0.07 | 12.97 ± 0.61 |
| baseline_noaug | 3 | 91.74 ± 0.81 | 86.94 ± 1.22 | 87.39 ± 1.05 | 7.78 ± 1.92 | 0.42 ± 0.04 | 4.89 ± 0.95 |

**Corruption robustness on validation (%; seen = sev 1-3, held-out = sev 4-5)**

| experiment | seeds | mean_corr_acc_seen | mean_corr_acc_heldout | worst_class_corr_acc_seen | worst_class_corr_acc_heldout | worst_cell_acc_seen | worst_cell_acc_heldout |
|---|---|---|---|---|---|---|---|
| baseline_noaug | 3 | 70.88 ± 0.29 | 53.92 ± 0.71 | 0.46 ± 0.16 | 0.14 ± 0.24 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| baseline_noaug | 3 | 81.63 ± 1.17 | 62.62 ± 1.03 | 3.52 ± 2.31 | 3.06 ± 1.58 | 0.37 ± 0.64 | 0.00 ± 0.00 |

Training time (min, mean): baseline_noaug 3.9, baseline_noaug 4.4
