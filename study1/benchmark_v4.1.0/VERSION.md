# Study 1 CPU benchmark: version record

Release: **v4.1.0**, 2026-11-10. Full model-pipeline CPU benchmark (six stages), implemented and smoke-tested. The final benchmark and the 24 training runs have NOT been started.

| File | Version | Bytes | SHA-256 (first 16) |
|---|---|---|---|
| bench_cpu.py | 4.1.0 | 20045 | 29b778670bbbaaac |
| bench_queue.py | 2.0.0 | 5514 | 1bc6517777495b51 |
| diag_score_gap.py | 1.0 | 7930 | ae89fdeddf053c63 |
| show_diag.py | 1.0 | 1654 | 21ac4e13c3af010a |
| verify_ids.py | 1.0 | 1264 | eb47ef4955546cbe |
| cpu_benchmark_methodology_v4.1.0.md | 4.1.0 | 6819 | 37171a191fb00793 |

Older files are kept unchanged: `study1_v3/bench_cpu_v4.py` (v4.0.0) and the original pipeline files in `study1_v3/`.

## Changelog
- 4.0.0: full pipeline timing (subwindows, stage 1, aggregation, MLP, player-match aggregation, Random Forest); 1 thread, batch one, 20 warm-ups, 5 repetitions; calibration before/after.
- 4.1.0 (bench_cpu.py): stores SHA-256 of the elimination-ID list and player-match list in each result file (`workload`); drift fields as calibration before/after.
- 2.0.0 (bench_queue.py): drift rule (after/before > 1.25 -> flag and rerun, max 3 attempts, 30 s pause, flagged attempts kept and logged), environment guard (no mixing of CPU environments), interleaved order for 24 runs.
- diag_score_gap.py 1.0: explains the gap between saved GPU scores and CPU scores. verify_ids.py 1.0: checks identical validation IDs across the four input variants.

## Checks passed on 2026-11-10 (Colab CPU, seed-17 w48_full models)
- Score gap: TCN 0.0296 in one player-match caused by one elimination 9e-8 below the threshold (GPU counted it above); float64 agrees with CPU; thresholds, weights and Random Forest unchanged; 0 decision changes. GRU score difference 1e-16.
- Validation IDs: identical in all four input variants (5,047 rows, 820 player-matches, SHA-256 prefix adeb98e4862d). v4.1.0 smoke run: elimination-ID hash 7ff72371412912e7, player-match hash 5d62249407396f49 (same for GRU and TCN).
- v4.1.0 full-validation smoke run: 820 player-matches, 5,047 eliminations, completed for GRU and TCN. Smoke timings are not for reporting.

## Environment of the checks
Colab CPU: Intel Xeon 2.20 GHz, 2 vCPUs (1 core), 12 GB RAM, Ubuntu 24.04, Python 3.13, TensorFlow 2.21.0, Keras 3.13.2, keras-tcn 3.5.6, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3, joblib 1.6.0, threadpoolctl 3.7.0.

## Known limits
- Only w48_full has real trained models so far; w96 and reduced-feature paths are tested on synthetic inputs until the 24 runs exist.
- MLPerf percentile and minimum-query rules were not verified from the paper; check before quoting.
- If the Colab CPU model differs at final-benchmark time, all 24 benchmarks are repeated in one environment.
