# Final retrieval report: Study 1 (default threshold), Study 2 (results and implementation)

Source: saved artifacts in the Drive archive `final_retrieval_small.zip` (Study 1 `study1_test` and `study1_runs`; Study 2 `study2_train_v1` and `study2_v3`). No retraining, no new experiments, manuscript untouched.
Test partition: 823 player-matches, 48 cheating (764 players). Validation: 820 player-matches, 52 cheating. Same test partition for Study 1 and Study 2.
Metrics are cheating-class unless named. FPR = FP/(FP+TN). SD = sample SD (n−1) over the 3 seeds (17, 42, 73).

## 1. CSV files

| File | Content |
|---|---|
| `study2_val_test_per_seed.csv` | 9 runs × (validation tuned, validation 0.5, test tuned): confusion matrix, F1, precision, recall, FPR, accuracy, weighted F1, AP, test AUC, thresholds |
| `study2_val_test_mean_sd.csv` | Mean and SD over seeds for the same rows |
| `study2_test_bootstrap_ci.csv` | Player-cluster bootstrap (B=10,000, seed 20261209) CIs and paired BERT−LR / BERT−XGB differences, from `bootstrap_test_results.json` |
| `study1_test_per_run_default05_and_tuned.csv` | 24 runs × test at threshold 0.5 and at the frozen validation threshold: confusion matrix and all metrics |
| `study1_test_default05_mean_sd.csv` | Test at 0.5, mean ± SD per configuration (3 seeds) |
| `study1_training_summary_per_run.csv` | Per Study 1 run: parameters, epochs, best epoch, thresholds, validation F1 at 0.5 and tuned |

Study 2 has test results only at the frozen validation-tuned threshold. A test evaluation at 0.5 was not run for Study 2 (validation at 0.5 exists).

## 2. Headline numbers (all recomputed from confusion matrices)

Study 2, test, tuned threshold, F1 mean (SD): LR 0.426 (0.028); XGBoost 0.292 (0.015); DistilBERT 0.431 (0.026). These match manuscript Table 12.
Study 2, validation, 0.5 threshold, F1 mean: LR 0.280; XGBoost 0.265; DistilBERT 0.310 (recall about 0.80 for LR and DistilBERT; FPR 0.27 and 0.23).
Study 1, test, F1 mean over all 24 runs: 0.371 at threshold 0.5 versus 0.447 at the frozen validation threshold. At 0.5 recall is 0.81–0.89 and FPR 0.17–0.19 in every configuration (mean F1 by config: GRU96full .388, GRU96red .391, TCN96full .377, TCN96red .379, TCN48full .375, GRU48red .357, GRU48full .353, TCN48red .351).

## 3. Verification against saved artifacts

Passed:
- Every F1, precision, FPR, accuracy and weighted F1 in the JSON files was recomputed from the saved confusion matrices (difference below 1e-9). Study 2: 27 rows; Study 1: 48 rows.
- Study 2: `result.json`, `validation_summary.csv`, `val_repro/metrics_val.json`, per-run `test_eval/metrics_test.json` and `eval_test_summary.json` agree. Frozen thresholds equal in `result.json`, `frozen_params.json` and test files.
- Study 2 code: SHA-256 of `stage2_lib.py`, `stage2_train.py`, `bench_stage2.py` equals the hashes in `FROZEN.json`. `PRETEST_CHECKS.json`: 85 manifest files, 0 mismatches; validation reproduction max F1 difference 0.
- Study 1: test confusion matrices at the tuned threshold equal those in `per_run_all.csv` for all 24 runs; thresholds equal `result.json`; `summary_test.csv` default-threshold F1 equals the recomputed values (24/24). Pipeline file SHA matches the hash recorded in `test_eval.py` (aecb40867548).

## 4. Study 2: implemented architecture and training (from `stage2_lib.py`, `stage2_train.py`, frozen protocol `fbea7ebf60b101ff`)

Input: full-8 channels, 96 ticks. 28 summary variables per elimination: mean, SD (ddof 1), min, max, range for vx, vy, ax, ay, th, plus t_elim, window_len, fire_count; rounded to 2 decimals. The same rounded vector feeds all three models (DistilBERT receives it as text `name value ; ...`). Train 22,156 eliminations (3,843 player-matches), validation 5,047 (820).
Thresholds (all models): elimination threshold maximises validation F1 (precision-recall curve, F1 with 1e-6 in the denominator); then the Study 1 player-match stage (binary_true_avg, binary_false_avg, original_prediction_avg → Random Forest, 100 trees, Gini, min_samples_split 10, min_samples_leaf 100, max_features sqrt, balanced class weights, random_state = seed); player-match threshold maximises validation F1. Test is read once by `stage2_eval.py` with frozen values.

| Model | Implementation |
|---|---|
| LR | scikit-learn LogisticRegression, L2, C=1.0, class_weight balanced, max_iter 5000, random_state=seed, StandardScaler fitted on train. Converged in 54 iterations (all seeds). |
| XGBoost | XGBClassifier: n_estimators 500, scale_pos_weight 2.864 (n_neg/n_pos, train), eval_metric logloss, early_stopping_rounds 50 on validation logloss, tree_method hist, n_jobs 2, random_state=seed; all other parameters library defaults. Best iteration 87, 138 trees fitted, in all 3 seeds. |
| DistilBERT | `distilbert-base-uncased` sequence classifier (2 labels; 66,955,010 parameters), AdamW lr 2e-5, weight_decay 0.01, batch 16, max_len 256, class-weighted cross-entropy (train class weights 0.675 / 1.932), exactly 4 epochs, no scheduler or warmup in the code. Checkpoint = epoch with highest validation elimination-level F1 (max over thresholds). Best epochs: seed17 3, seed42 4, seed73 2. Max tokens 230 (none above 256). GPU Tesla T4, torch 2.14.1+cu130, deterministic algorithms on. Training about 2,200 s per seed. |

Study 1 stage-1 settings (from `study1_pipeline.py`; unchanged from earlier): GRU 64+32 with LayerNorm and dropout 0.1, or TCN (64 filters, kernel 3, dropout 0.1, dilations 1, 2, 4); then 3×Conv1D(64, k3)+BN+ReLU, global average pooling, Dense 32, dropout 0.1, sigmoid; 6-tick subwindows; Adam, binary cross-entropy, batch 256, up to 500 epochs, ReduceLROnPlateau (0.5, patience 20, min 1e-4), EarlyStopping patience 50 on validation loss (best weights restored); balanced class weights. Parameters: GRU 57,601 (full) / 57,217 (reduced); TCN 103,873 / 103,361.

## 5. Flags: inconsistencies and missing information

1. **LR and XGBoost vary only through the Random Forest stage.** The elimination threshold is identical across seeds (LR 0.4709, XGBoost 0.3830), XGBoost stops at iteration 87 in every seed, and LR converges identically. With `random_state` only affecting the player-match Random Forest, the seed SD for these two models does not include training-seed variance of the first stage. Suggested wording: "seed variation arises from the Random Forest aggregation stage".
2. **DistilBERT epochs.** The manuscript says "≤4 epochs"; the code trains exactly 4 epochs and keeps the best-validation checkpoint. Seed 73 peaked at epoch 2 (validation F1 0.434, then 0.383 and 0.385).
3. **XGBoost defaults are not logged.** The saved model file does not store learning rate or depth. The trees have 127 nodes, consistent with the default depth 6, but values were not saved; write "library defaults" without numbers. The xgboost, scikit-learn and transformers versions used for training are not recorded in the training outputs (only torch and GPU for DistilBERT). The benchmark environment versions (xgboost 3.4.1, scikit-learn 1.6.1) are recorded, but training may have run in a different Colab session.
4. **`FROZEN.json`** has `load_asserts_train_val_only: false`. `FROZEN_addendum.json` states this came from a wrong string match in the check, not test access, and shows that `load(test)` is refused. Worth one sentence in the data-integrity statement.
5. **`PRETEST_CHECKS.json`** notes player-match decision-count differences in 3 validation-reproduction runs from CSV float re-parsing at scores equal to the frozen threshold; F1, TP and FP reproduce exactly.
6. **Study 1 resumed runs.** Two of the 24 training runs resumed from a checkpoint (`resumes` column); the test evaluation reports `resumed_run: false` for all 24. I did not examine whether resuming changed those runs' results.
7. **Study 2 has no test-set results at threshold 0.5.** If the manuscript needs them, the saved test predictions cannot give them without re-scoring; not done, per instructions.
8. Validation F1 at the tuned threshold is optimistic by construction (the threshold was chosen on it); report test as the performance measure.
9. Not checked here: reference-environment versions for Study 1 training beyond the files already read; the raw data counts.
