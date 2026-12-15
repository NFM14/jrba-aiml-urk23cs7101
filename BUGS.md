# BUGS.md – ml_utils.py bug fixes

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|----------|-----------------|-------------------|-----|----------------|
| 1 | encode_labels | `encode_labels(["Yes", " no "])` crashes with `KeyError: 'Yes'` | `LABELS[v]` looks up the raw value, but LABELS only has lowercase keys with no spaces | `LABELS[v.strip().lower()]` | `test_encode_labels_ignores_case_and_spaces` failed with a KeyError traceback |
| 2 | split_and_scale | No error, but the scaler learns the mean/std of the test rows too (data leakage) | `StandardScaler().fit(X)` is called on all of X **before** `train_test_split` | Split first, then `StandardScaler().fit(X_train)` | `test_split_and_scale_fits_scaler_on_training_rows_only`: training-column means were not exactly 0 |
| 3 | apply_threshold | A probability equal to the threshold (0.5) gives 0 instead of 1 | Uses `p > threshold` instead of `p >= threshold` | Changed `>` to `>=` | Starter test `test_threshold_equal_counts_as_churn` failed: got `[0]`, expected `[1]` |
| 4 | confusion_counts | Returns (3, 2, 1, 2) instead of (3, 1, 2, 2) – FP and FN are swapped | The branch `actual == 1 and predicted == 0` adds to `fp`; the `else` branch adds to `fn` | That branch now adds to `fn`; the `else` branch (actual 0, predicted 1) adds to `fp` | `test_confusion_counts_false_positive_and_false_negative` failed; checked by hand against the definitions |
| 5 | precision_recall | `ZeroDivisionError` when the model predicts no churners (TP + FP = 0) | Divides `tp / (tp + fp)` with no check for 0 | Return 0.0 when the bottom of the fraction is 0 | `test_precision_recall_no_zero_division` showed a ZeroDivisionError traceback |
| 6 | f1 | `f1(1.0, 0.5)` gives 0.75 instead of 0.667 | Uses the ordinary average `(P + R) / 2`, not the harmonic mean | `2 * P * R / (P + R)` (0.0 when both are 0 is kept) | `test_f1_is_harmonic_mean` failed: 0.75 != 0.667 |

All 6 fixes are in their own commit starting with `Fix:`, each together with its test.
