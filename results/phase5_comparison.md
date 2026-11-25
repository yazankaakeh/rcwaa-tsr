**Clean validation (selected checkpoint; % except NLL)**

| experiment | seeds | accuracy | macro_f1 | balanced_accuracy | worst_class_recall | nll | ece |
|---|---|---|---|---|---|---|---|
| baseline_noaug | 3 | 91.74 ± 0.81 | 86.94 ± 1.22 | 87.39 ± 1.05 | 7.78 ± 1.92 | 0.42 ± 0.04 | 4.89 ± 0.95 |
| fixed_prob | 3 | 93.58 ± 1.33 | 90.93 ± 1.69 | 91.06 ± 1.76 | 24.44 ± 18.36 | 0.31 ± 0.04 | 3.90 ± 0.64 |
| augmix | 3 | 93.80 ± 0.67 | 90.87 ± 1.58 | 90.82 ± 1.92 | 35.56 ± 6.94 | 0.28 ± 0.04 | 3.30 ± 0.39 |
| rcwaa | 3 | 93.21 ± 0.87 | 89.53 ± 2.20 | 89.48 ± 2.02 | 27.78 ± 18.36 | 0.35 ± 0.04 | 3.94 ± 0.50 |

**Corruption robustness on validation (%; seen = sev 1-3, held-out = sev 4-5)**

| experiment | seeds | mean_corr_acc_seen | mean_corr_acc_heldout | worst_class_corr_acc_seen | worst_class_corr_acc_heldout | worst_cell_acc_seen | worst_cell_acc_heldout |
|---|---|---|---|---|---|---|---|
| baseline_noaug | 3 | 81.63 ± 1.17 | 62.62 ± 1.03 | 3.52 ± 2.31 | 3.06 ± 1.58 | 0.37 ± 0.64 | 0.00 ± 0.00 |
| fixed_prob | 3 | 91.71 ± 1.60 | 84.43 ± 3.01 | 22.31 ± 18.64 | 16.25 ± 14.33 | 14.44 ± 16.37 | 3.33 ± 5.77 |
| augmix | 3 | 88.19 ± 0.89 | 74.13 ± 1.07 | 33.52 ± 13.56 | 18.75 ± 7.23 | 6.67 ± 5.09 | 0.00 ± 0.00 |
| rcwaa | 3 | 91.35 ± 0.78 | 84.56 ± 0.92 | 12.59 ± 11.30 | 9.86 ± 10.23 | 5.93 ± 7.56 | 4.44 ± 7.70 |

Training time (min, mean): baseline_noaug 4.4, fixed_prob 5.3, augmix 8.6, rcwaa 7.0
