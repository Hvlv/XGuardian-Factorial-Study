# Study 1: CPU inference benchmark methodology (v4.1.0)

## Scope
- Measures inference only (never training) of the complete XGuardian prediction pipeline for one saved run.
- Starts from standardized features. Raw-data loading, feature extraction and standardization are excluded.
- Validation partition only (820 player-matches, 5,047 eliminations). The test partition is never read. Player-matches are never truncated.

## Timed stages (per player-match)
1. Six-tick subwindow construction
2. Stage-1 embedding-CNN (GRU-CNN or TCN-CNN) on all subwindows of one elimination
3. Elimination-level aggregation (mean, std, min, max)
4. Elimination MLP
5. Player-match aggregation (3 Random Forest inputs)
6. Random Forest prediction and decision threshold

Total inference time of a player-match = stages 1-6 summed. Stages 1-4 repeat once per elimination; stages 5-6 run once.

## Conditions (same for all 24 models)
- Google Colab CPU runtime, GPU hidden before TensorFlow loads. One process per model.
- One thread (TensorFlow intra/inter-op, OMP, MKL, OpenBLAS, scikit-learn n_jobs=1, threadpoolctl) and the process pinned to one CPU core.
- Batch of one: each call processes one elimination (all its 43 or 91 subwindows together).
- 20 warm-up calls, then 5 timed repetitions of the full validation pass. Per-item value = median over the 5 repetitions.
- Timer: time.perf_counter_ns. Run order is interleaved by `bench_queue.py` (GRU/TCN alternate; configuration order reversed for every second seed).
- Logged per run: CPU model, cores available, RAM, OS, kernel, library versions, thread settings, file hashes, CPU steal time, and a fixed matrix-multiply calibration before and after the run (drift check).

## Reported measures
Latency per elimination; total latency per player-match (mean, median, p95); per-stage latency and share; decision latency after the last elimination; slope and intercept of total time against number of eliminations; eliminations and player-matches per second (single stream); parameters and file sizes; process memory (RSS) and its increase over the TensorFlow baseline; eliminations per player-match (workload).

## Built-in checks
- Sum of stage times is about 99.7% of wall-clock time, so no stage is missing.
- A 20 ms sleep reads about 20.15 ms (units correct).
- Player-match scores and decisions on CPU are compared with the scores saved at training time (same weights). A difference larger than 1e-3 is listed, not hidden (see "Score gap to the saved GPU results").
- The repetitions' outputs are identical.

## Drift rule (fixed before the final benchmark)
- Every run measures a fixed calibration (200 float32 matrix multiplications, 200 x 200) before and after the timed passes.
- Ratio = calibration after / calibration before. If the ratio is above **1.25**, the run is flagged and repeated.
- `bench_queue.py` repeats a flagged run up to 3 times with a 30 s pause. Every flagged attempt is kept (`.attempt<k>_flagged`) and written to `bench_queue_log.jsonl` (events: reference_set, skip_done, accepted, drift_flag_rerun, drift_unresolved, env_mismatch, failed). Nothing is deleted.
- If the ratio stays above 1.25 after 3 attempts, the run is marked `drift_unresolved` and is reported as such; it is not silently kept.
- Environment guard: the first accepted run writes `bench_reference_env.json` (CPU model, cores, library versions, thread settings, script version, ID hashes). A later run whose fingerprint differs is not accepted (`env_mismatch`), so results from different CPU environments are never mixed. If the Colab CPU model changes between sessions, all 24 runs are redone in one environment.

## Identical workload across the four input variants
- `val_ids.csv` of w96_full, w96_reduced, w48_full and w48_reduced is identical in columns, row order and every value (5,047 rows, 820 player-matches, SHA-256 prefix adeb98e4862d).
- Each benchmark file stores the hash of the elimination IDs and the player-match IDs (`workload`), so the check repeats automatically for every run; `bench_cpu.py` stops if the counts differ from 820 and 5,047.
- Note: `steamid` is written in scientific notation in these files (for example 7.65611995639149e+16). All 820 player-match keys are still distinct, and the same format is used in the saved scores.

## Score gap to the saved GPU results (investigated, v4.1.0)
- TCN seed-17 run: one player-match (21 eliminations) has a Random Forest score of 0.6048 on the saved GPU run and 0.5752 on CPU (difference 0.0296). All other 819 match to 1e-3 or better.
- Cause: one elimination has an MLP probability only 9e-8 below the elimination threshold (0.43365306). The saved GPU run counted it as cheating (13 of 21), the CPU run does not (12 of 21). A float64 recomputation gives the same side as the CPU (below the threshold). The Random Forest input `binary_true_avg` changes from 13/21 to 12/21, and the forest splits on it.
- Threshold, weights and Random Forest are the same. Batch and single-elimination CPU paths agree (largest difference 1.2e-7 in stage 1, 7.5e-7 in the MLP; 0 elimination decisions differ). The GRU run shows the same effect (one elimination 2e-7 below its threshold, one binary count differs) without changing its score.
- Conclusion: the implementation is correct. The gap is a float32 difference between GPU and CPU that is amplified by a hard threshold, in one of 820 player-matches. It does not change any player-match decision at the validation threshold.

## Link to MLPerf Inference (Reddi et al., 2020)
The design follows the MLPerf Inference principles: a fixed model and dataset for every system; a single-stream scenario (one query at a time) with latency as the metric; warm-up before timing; many queries and repeated runs; a check that the benchmarked model still gives the correct outputs; tail latency reported next to the typical value; full disclosure of hardware and software. Differences: MLPerf reports a fixed tail percentile defined in its rules, we report median and p95; we use our own dataset and pipeline. Check the exact MLPerf percentile and minimum-query rules in the paper before quoting them.

## Limitations of Colab
- Shared virtual CPU (Intel Xeon 2.20 GHz, 2 vCPUs = 1 physical core with hyper-threading, 12 GB RAM). Other tenants can slow the machine. Run-to-run variation is expected, and the CPU model can differ between sessions.
- The 5 repetitions and the calibration check reduce, but do not remove, this noise. Absolute times do not transfer to another machine. Ratios between configurations are the main result.
- Numbers describe a CPU running TensorFlow/Keras plus scikit-learn, not an optimized production server.
- Process memory (RSS) includes the TensorFlow runtime (about 850 MB), so model-specific memory is read from the increase over that baseline.
