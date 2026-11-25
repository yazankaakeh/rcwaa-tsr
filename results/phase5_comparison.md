**Clean validation (selected checkpoint; % except NLL)**

| experiment | seeds | accuracy | macro_f1 | balanced_accuracy | worst_class_recall | nll | ece |
|---|---|---|---|---|---|---|---|
| baseline_noaug | 3 | 81.62 ± 0.95 | 73.31 ± 1.50 | 73.82 ± 1.42 | 0.00 ± 0.00 | 1.09 ± 0.07 | 12.97 ± 0.61 |
| fixed_prob | 3 | 86.08 ± 0.90 | 80.26 ± 0.49 | 80.45 ± 1.08 | 4.44 ± 5.09 | 0.69 ± 0.04 | 9.04 ± 0.65 |
| augmix | 3 | 86.77 ± 1.30 | 79.76 ± 1.29 | 80.03 ± 1.35 | 0.00 ± 0.00 | 0.60 ± 0.04 | 7.90 ± 0.99 |
| rcwaa | 3 | 85.98 ± 1.29 | 79.38 ± 2.92 | 79.50 ± 3.27 | 1.11 ± 1.92 | 0.71 ± 0.05 | 8.93 ± 1.16 |

**Corruption robustness on validation (%; seen = sev 1-3, held-out = sev 4-5)**

| experiment | seeds | mean_corr_acc_seen | mean_corr_acc_heldout | worst_class_corr_acc_seen | worst_class_corr_acc_heldout | worst_cell_acc_seen | worst_cell_acc_heldout |
|---|---|---|---|---|---|---|---|
| baseline_noaug | 3 | 70.88 ± 0.29 | 53.92 ± 0.71 | 0.46 ± 0.16 | 0.14 ± 0.24 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| fixed_prob | 3 | 83.70 ± 0.82 | 76.42 ± 0.67 | 3.24 ± 4.05 | 2.50 ± 2.20 | 0.74 ± 1.28 | 0.00 ± 0.00 |
| augmix | 3 | 79.25 ± 0.95 | 64.91 ± 0.65 | 0.28 ± 0.48 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| rcwaa | 3 | 83.38 ± 0.91 | 75.27 ± 1.04 | 5.19 ± 2.25 | 2.92 ± 1.82 | 0.74 ± 1.28 | 0.00 ± 0.00 |

Training time (min, mean): baseline_noaug 3.9, fixed_prob 4.7, augmix 6.7, rcwaa 5.7
