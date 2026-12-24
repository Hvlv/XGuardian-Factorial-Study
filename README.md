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
| `supplementary/abc/` | ABC original-partition evaluation: `code/` (queue, recovery, frozen test evaluation `abc_test_eval.py` and its pre-amendment version `abc_test_eval_frozen_original.py`, analysis + player-cluster bootstrap `abc_test_analyze.py`, wrapper `ref_repro_queue.py` for the reference replications), `eval/` (test freeze with 27 input hashes, freeze amendment, test-access log, verification and run logs), `protocol_frozen.json` |
| `results/` | CSV tables for Study 1, Study 2, ABC (`results/abc/`, raw analysis outputs incl. bootstrap CSVs in `raw_analysis/`) and the aggregation control (`results/aggregation_control/`, frozen protocol, validation thresholds and strata in `frozen/`); per-run Study 1 artifacts packed in `results/study1/run_artifacts.zip` (`result.json`, `frozen_params.json`, CPU benchmark) and `test_eval_json.zip` (held-out evaluation JSON per run) |
| `figures/` | Figures 2 and 3 of the manuscript (PDF and PNG) and `make_figures.py`, a standalone script that redraws both from `results/study1/` CSVs (plain matplotlib; sizes within about 2% of the shipped figures, not pixel-identical) |
| `docs/verification_report.md` | Verification of the final tables against the saved artifacts, with flagged inconsistencies |
| `docs/review_evidence_report_C1-C7.md` | Evidence report for the seven peer-review comments (window geometry, stored identifiers, downstream fitting, published metrics, benchmark repetitions, library versions, related work); manuscript v15 is the reference |
| `results/abc/zenodo_v2_confusion_derived_metrics.csv` | Cheating-class and weighted metrics derived by arithmetic from the confusion counts on the XGuardian Zenodo v2 record (six rotations). Counts are the authors' corrected record, not our reproduction |
| `results/study2_cpu_first_pass/first_pass_latency_per_seed.csv` | Study 2 CPU benchmark: first-pass vs all-pass player-match latency per seed and model (aggregates only) |
| `study2/analysis/first_pass_latency.py` | Script that writes that CSV from `bench_cpu_official.json` and `bench_pm_total_ms_official.npy` (the `.npy` files are not in this repository) |

## Key facts

- Test partition: 823 player-matches (48 cheating), 764 players. Validation: 820 (52 cheating). Seeds 17, 42, 73.
- Cheating-class F1 is the primary metric. FPR is FP/(FP+TN).
- Thresholds are chosen on validation only. Each frozen model was evaluated once on test.
- Study 2 code SHA-256 values equal those in `study2/results/FROZEN.json`.

## Reproducing

Scripts were run in Google Colab (T4 for training, CPU-only Xeon 2.20 GHz for benchmarks). They contain Colab/Drive paths (`/content/drive/MyDrive/XGuardian_runs/...`) that must be edited. Study 1 environment: Python 3.13, TensorFlow 2.21.0, Keras 3.13.2, keras-tcn 3.5.6, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3. Study 2 CPU benchmark: torch 2.14.1+cpu, xgboost 3.4.1, scikit-learn 1.6.1. Training library versions for Study 2 LR/XGBoost/DistilBERT were not recorded.

Exact bit-for-bit repetition of GPU training is not expected.

## Known gaps

- **Aggregation control:** there is no standalone script. Only its frozen protocol, validation thresholds, elimination-count strata and result tables are included (`results/aggregation_control/`). No driver script for it was found in the project archive.
- Split construction scripts (`build_split.py`, `check_windows.py`) and the data preparation steps are not included; the split itself needs the restricted dataset (see `DATA.md`).
- Cloud-side analysis cells that produced some derived CSVs in `results/` (ABC clean tables, Study 2 summaries) are not included as scripts; the underlying raw outputs and the checksums are.
- The reference replications of the authors' recipe (`ref_repro_queue.py`) are included only as the wrapper; the authors' scripts must be obtained from their Zenodo record.
- Study 2 training library versions: scikit-learn 1.6.1 (stamped in the saved pickles), XGBoost 3.4.1 (stamped in the saved model files) and PyTorch 2.14.1+cu130 are recoverable; transformers, Python, NumPy and pandas versions were not recorded (see `docs/review_evidence_report_C1-C7.md`, C6).
- `first_pass_latency.py` needs the per-player-match timing arrays (`bench_pm_total_ms_official.npy`), which are not published here; its output CSV is.
- Stored player identifiers in the original data are float64-rounded scientific notation; no lossless identifiers exist in the files we used, and none are published here.
- No license is set yet.

## Citation

Add the final citation and DOI after publication.
