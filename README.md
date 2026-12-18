# XGuardian Factorial Study: code and result artifacts

Companion repository for the manuscript **"Detection–Efficiency Trade-offs in Server-Side Aim-Assist Detection: A Factorial Study of XGuardian"** (Aljabri and Filimban).

It contains the scripts we ran and the saved numerical results behind every table. It does not contain the dataset, trained weights, or the original XGuardian authors' code (see `DATA.md`).

## Layout

| Path | Content |
|---|---|
| `study1/pipeline/` | `study1_pipeline.py` (stage-1 GRU/TCN + CNN, elimination MLP, Random Forest; sha12 `aecb40867548`), queue runner, test-access audit |
| `study1/test_eval/` | Freeze check, freeze manifests, and the one-shot held-out evaluation scripts (`test_eval.py`, `test_eval_v1_1.py` adds `--deterministic`) |
| `study1/benchmark_v4.1.0/` | CPU benchmark (protocol v4.1.0): script, queue, methodology, version record |
| `study1/analysis/` | Factorial OLS, bootstrap and Pareto analysis (`analysis.py`) and figure script (`figs.py`) |
| `study2/code/` | Frozen Study 2 code (LR, XGBoost, DistilBERT), evaluator, bootstrap, CPU benchmark |
| `study2/results/` | Per-seed `result.json`, validation and test metrics, freeze files, bootstrap, CPU benchmark JSONs |
| `supplementary/` | ABC original-partition queue and recovery scripts |
| `results/` | CSV tables for Study 1, Study 2, ABC and the aggregation control; per-run Study 1 artifacts packed in `results/study1/run_artifacts.zip` (`result.json`, `frozen_params.json`, CPU benchmark) and `test_eval_json.zip` (held-out evaluation JSON per run) |
| `figures/` | Figures 2 and 3 of the manuscript (PDF and PNG) |
| `docs/verification_report.md` | Verification of the final tables against the saved artifacts, with flagged inconsistencies |

## Key facts

- Test partition: 823 player-matches (48 cheating), 764 players. Validation: 820 (52 cheating). Seeds 17, 42, 73.
- Cheating-class F1 is the primary metric. FPR is FP/(FP+TN).
- Thresholds are chosen on validation only. Each frozen model was evaluated once on test.
- Study 2 code SHA-256 values equal those in `study2/results/FROZEN.json`.

## Reproducing

Scripts were run in Google Colab (T4 for training, CPU-only Xeon 2.20 GHz for benchmarks). They contain Colab/Drive paths (`/content/drive/MyDrive/XGuardian_runs/...`) that must be edited. Study 1 environment: Python 3.13, TensorFlow 2.21.0, Keras 3.13.2, keras-tcn 3.5.6, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3. Study 2 CPU benchmark: torch 2.14.1+cpu, xgboost 3.4.1, scikit-learn 1.6.1. Training library versions for Study 2 LR/XGBoost/DistilBERT were not recorded.

Exact bit-for-bit repetition of GPU training is not expected.

## Known gaps

- The ABC evaluation, aggregation-control and ABC bootstrap scripts are not yet included; only their result tables are (`results/abc`, `results/aggregation_control`).
- Figure-generation code for the two manuscript figures is not included as a standalone script.
- No license is set yet.

## Citation

Add the final citation and DOI after publication.
