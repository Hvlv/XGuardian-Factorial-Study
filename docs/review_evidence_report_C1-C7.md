# Evidence report for the peer-review comments C1–C7

Reference manuscript: v15 (38 pages). Nothing was modified, retrained, rerun or newly run. Every number below comes from a saved file, a log or a source paper, and the source is named beside it.

**Status legend.** VERIFIED = checked against the file or paper named. LIMITATION = can only be acknowledged, not resolved.

**Final update (24 Dec, after Drive was mounted):** C1, C2 and C6 are now verified from Drive files. C4 and C5 were extended as requested. Nothing is pending except what is listed under "Not resolvable" at the end. Paths of the form `repo/...` are in the public repo `Hvlv/XGuardian-Factorial-Study`.

---

## C1 (MAJOR): decision time vs post-marker ticks

**Verified findings**

1. **Window geometry as designed.** XGuardian builds one window per elimination event, spanning m ticks before and n ticks after the elimination tick with m+n = 96. The chosen setting is 64 before and 32 after (XGuardian, Sec 4.1.2, 4.2, 5.4.1, Fig. 6a). Post-elimination ticks are therefore part of the model input. v15 §3.2 says the marker is at zero-based position 63. That gives 63 pre-marker ticks, the marker tick, and 32 post-marker ticks (positions 64–95). This is consistent with "64 before" if the 64 includes the marker tick.
2. **Tick rate is not stated by XGuardian.** Sec 5.4.1 (96 ticks ≈ 1.5 s) and Sec 5.8 (7 ticks = 109.375 ms) imply about 64 ticks/s. That is an inference. The Zenodo record page also states no tick rate. An independent source gives 64 ticks/s for CS2 (AntiCheatPT, Sec III-A), but that is a different paper. Recommendation: write "about 64 Hz (implied by XGuardian Sec 5.4.1/5.8)" or avoid converting to seconds.
3. **Retrospective operation is confirmed from the original paper.** XGuardian detection runs offline on post-match replay files, asynchronously (Sec 2.3, 3.2, 5.9).
4. **Retrospective operation is confirmed in our code.**
   - `repo/study1/pipeline/study1_pipeline.py` loads fully prepared `train/val_X.npy` windows. It has no streaming or incremental code path.
   - `repo/study2/code/bench_stage2.py` (header lines 1–14) starts timing from standardized windows.
   - The benchmark JSON field `decision_latency_after_last_elimination_ms` measures only the computation after the last elimination's window already exists.
5. **Observation-window availability is different from CPU inference latency.**
   - A decision for an elimination needs its full window. For w96 that is 32 ticks after the marker, which is about 0.5 s at 64 Hz if that rate is accepted (derived). For w48 the design is 16 post-marker ticks (derived from the §3.3 crop, positions 32–79), about 0.25 s at the same rate.
   - The CPU latency is a separate quantity, measured on windows that already exist. Study 2, seed 17, `repo/study2/results/cpu_benchmark/seed17/*/bench_cpu_official.json`, `decision_latency_after_last_elimination_ms` (median over the 820 player-matches):

     | Model | Median | 95th percentile |
     |---|---|---|
     | LR | 7.44 ms | 8.99 ms |
     | XGBoost | 7.88 ms | 10.15 ms |
     | DistilBERT | 374.5 ms | 575.1 ms |

     These numbers are post-window compute only.
   - The ordering of the two quantities matters for "efficiency" claims. The 48-tick configuration shortens the post-marker observation wait and reduces compute, and these are independent effects.

6. **Measured marker positions in the prepared arrays** (Drive `XGuardian_runs/inputs_seed17/{w96_full,w48_full}/{train,val}_X.npy`, channel 2 = `isKilling`, argmax per window; test arrays not opened):

   | Input | Partition | Windows | Marker position (all windows) | Pre-marker ticks | Post-marker ticks |
   |---|---|---|---|---|---|
   | w96_full (96 ticks) | train | 22,156 | 63 in 22,156 of 22,156 | 63 | 32 |
   | w96_full | val | 5,047 | 63 in 5,047 of 5,047 | 63 | 32 |
   | w48_full (48 ticks) | train | 22,156 | 31 in 22,156 of 22,156 | 31 | 16 |
   | w48_full | val | 5,047 | 31 in 5,047 of 5,047 | 31 | 16 |

   So the v15 geometry is confirmed: 96 ticks = 63 + marker + 32; 48 ticks = 31 + marker + 16. `variant_info.json` for w96 records `window_ticks` 96 and positions 0–95.

**Remaining limitations**
- LIMITATION: the benchmark excludes the post-marker wait, demo parsing and feature extraction (already in the manuscript Limitations).
- The 48-tick crop script (`build_split.py` / `check_windows.py`) is on Drive and not in the repo (README "Known gaps"). The geometry above is measured from the arrays, not from that script.

**Recommended manuscript changes**
- Add one sentence in §3.3 separating "observation availability (pre-marker + marker + post-marker ticks, with the post-marker count stated for 96 and 48 ticks)" from "measured CPU latency (computed after the window exists)".
- State that all detection here is retrospective on recorded demos.
- Do not claim real-time or live-deployment feasibility.
- Cite XGuardian Sec 4.1.2 and Fig. 6a for 64+32.

---

## C2 (MAJOR): stored-ID precision and scientific notation

All numbers in this section are **measured** unless a line is explicitly marked "hypothetical". Only aggregates are reported; no identifier is listed.

**Measured findings, our prepared inputs** (`inputs_seed17/w96_full/{train,val,test}_ids.csv`, read as text)

| Partition | Elimination rows | Distinct stored IDs | Stored as scientific notation | All IDs exact multiples of 16 |
|---|---|---|---|---|
| train | 22,156 | 3,565 | 22,156 of 22,156 | yes |
| val | 5,047 | 764 | 5,047 of 5,047 | yes |
| test | 4,768 | 764 | 4,768 of 4,768 | yes |

- **Stored-ID overlap across partitions: train–val 0, train–test 0, val–test 0.** The union is 5,093 distinct stored IDs (3,565 + 764 + 764), which matches v15.
- Smallest gap between any two distinct stored IDs (all 5,093 together): 32. No pair is within 16 of each other.
- Stored IDs with both labels, by player-match label: train 49, val 11 (test 17, from the saved test predictions), total 77, which matches v15. No `(stored ID, match)` pair has two labels.

**Measured findings, the authors' original CSVs** (Drive `XGuardian_runs/repro/stage12/{Train,Validation,Test}_cleaned.csv`; row counts 992,064 / 1,014,624 / 1,062,528 equal the tick counts in XGuardian Table 2 for splits A, B, C):

| File | Rows | Distinct raw `steamid` strings | Plain 17-digit integers | Scientific notation | Significant digits (min–max) | Floats with more than one raw string |
|---|---|---|---|---|---|---|
| Train (A) | 992,064 | 1,769 | 0 | 1,769 | 13–16 | 0 |
| Validation (B) | 1,014,624 | 1,742 | 0 | 1,742 | 13–16 | 0 |
| Test (C) | 1,062,528 | 1,814 | 0 | 1,814 | 13–16 | 0 |

- **No lossless identifiers exist in the original CSVs.** Every `steamid` is already in scientific notation, with no 17-digit integer form. A header scan of the Drive project folder found 62 CSVs with a `steamid` column outside the ID, score and prediction outputs. I read the format of the three cleaned files above and listed only the first six hits, so I cannot claim the other files hold no differently formatted IDs. The large Zenodo archive was not downloaded, as instructed, so I cannot say what format its raw files use.
- **The same account does not appear under different stored strings** within the original CSVs: no float value has more than one raw string.
- **The authors' original A/B/C partitions are not disjoint at the stored-ID level.** Shared stored IDs: train–val 66, train–test 82, val–test 95. The union of the three is 5,093 stored IDs, the same total as our re-split. Our player-disjoint split therefore reassigned these players, and its zero overlap is measured above.
- The 13–16 significant digits are consistent with shortest-form float64 text, where trailing zeros are dropped. I did not test whether any string is coarser than float64.
- Within one stored-ID value, merged distinct accounts cannot be seen in any file. **The data cannot give a measured collision rate.**

**Hypothetical estimate (not a finding, not evidence of the actual collision rate).** If the 5,093 accounts were placed uniformly at random on the 16-spaced float64 grid over the observed span (1.63e9), the expected number of colliding pairs would be about 0.13. Real accounts are not uniformly spread, so this number only illustrates scale. It should not be cited as a rate.

**What the existing files can and cannot show**
- Can show: the format, the grid spacing, zero cross-partition overlap in our split, the overlap in the original split, and consistent single-string mapping.
- Cannot show: whether two different real accounts share one stored ID, or whether a both-label ID is one account or a merge (XGuardian labels per player per match, Sec 5.1.1).

**Context from other papers** (not about identifier precision): AntiCheatPT splits by match (Sec III-C1). XGuardian splits at the demo level and does not say whether players cross partitions (Sec 5.1.1). HAWK does not report its split method or ID handling.

**Remaining limitations**
- LIMITATION: account-level disjointness cannot be proven, only stored-ID-level disjointness.

**Recommended manuscript changes**
- State that stored IDs are float64-rounded (multiples of 16) in scientific notation, that the authors' original CSVs already have this form, and that no lossless identifiers exist in the files used.
- Say the split is player-disjoint at the stored-ID level (measured, zero overlap in all three pairs), and that the authors' original A/B/C partitions share 66 / 82 / 95 stored IDs.
- Keep "stored identifiers may not perfectly distinguish original accounts" in Limitations. Do not quote the 0.13 figure as a rate.

---

## C3 (MAJOR): downstream in-sample fitting

**Verified: how inputs are generated, per script**

| Stage | Study 1 (`repo/study1/pipeline/study1_pipeline.py`) | Study 2 (`repo/study2/code/stage2_lib.py`, `stage2_train.py`) |
|---|---|---|
| Stage-1 model | Embedding + CNN trained on train windows. Validation used for checkpointing, ReduceLROnPlateau and early stopping (patience 50, best weights restored). | LR on train; XGBoost on train with validation logloss early stopping (patience 50); DistilBERT checkpoint chosen by validation elimination-level F1. |
| Elimination-level inputs to the downstream stage | `predict_agg(Wtr)` uses the final best-validation stage-1 model on its own training windows (in-sample). Val inputs are out-of-sample. | `ptr, pva = f(Ctr), f(Cva)`: the final model scores its own training rows (in-sample) and the validation rows (out-of-sample). |
| Elimination MLP | Trained on the in-sample train aggregates; validation used for early stopping. | None (Study 2 replaces the stage-1 model and MLP with one scorer). |
| Elimination threshold | argmax validation F1 | argmax validation F1 (`best_f1_threshold`) |
| Player-match table | `pm_table(itr, ytr, agg.predict(Atr))`: train rows use in-sample outputs, thresholded with the validation-chosen threshold. | `pm_stage`: `Ptr = pm_table(ids_tr, y_tr, p_tr, thr)` (in-sample), `Pva = pm_table(..., p_va, thr)` (out-of-sample). |
| Random Forest (100 trees, min_samples_leaf 100, min_samples_split 10, sqrt, balanced weights) | Fit on `Ptr[FEATS]` (in-sample features). | Same, `rf.fit(Ptr[FEATS], Ptr.isCheater)`. |
| Player-match threshold | argmax validation F1 of RF scores | same |
| Test path (`repo/study1/test_eval/test_eval.py`, `repo/study2/code/stage2_eval.py`) | Applies frozen models and thresholds, trains and tunes nothing. | Same; asserts a one-time test evaluation. |

**Out-of-fold predictions were not used anywhere** (no cross-fitting in either study).

**Evidence that the mismatch is real** (the gaps combine two things: upstream in-sample inputs and the RF scoring its own training rows, so they cannot be attributed to the upstream stage alone):
- Study 1, 24 runs (`repo/results/study1/run_artifacts.zip`, `result.json`): player-match F1 at threshold 0.5, train 0.431 vs validation 0.357 on average (train recall 0.906 vs 0.821).
- Study 2, 3 seeds each (`repo/study2/results/seed*/*/result.json`):

  | Model | Elimination AUC train → val | PM F1 at 0.5 train → val | PM recall train → val |
  |---|---|---|---|
  | LR | 0.670 → 0.640 | 0.331 → 0.280 | 0.863 → 0.808 |
  | XGBoost | 0.925 → 0.649 | 0.843 → 0.265 | 0.988 → 0.353 |
  | DistilBERT | 0.677 → 0.642 | 0.369 → 0.310 | 0.881 → 0.801 |

  XGBoost is the clearest case. Its in-sample elimination scores are far better than its out-of-sample scores, so the RF learns feature distributions the validation and test inputs do not reproduce.

**Remaining limitations**
- LIMITATION: this protocol follows the authors' aggregation (XGuardian Sec 4.2, Table 15–16; the original paper does not state whether the aggregation inputs are out-of-fold, so "not stated" is the honest description). v15 already says "potential in-sample fitting effects".
- LIMITATION: choosing thresholds on validation does not remove the mismatch. It only picks operating points. The RF's learned decision function is still fitted to in-sample features. Do not present threshold tuning as the remedy.
- LIMITATION: absolute Study 2 differences between models may partly reflect how differently each model overfits its training rows (XGBoost especially). Study 1's comparisons share one pipeline, so the same bias applies to all 8 configurations, but its size per configuration is not quantified here.

**Recommended manuscript changes**
- Add the table above in condensed form (or in a supplement) and state "no out-of-fold predictions were used".
- In Limitations: state that downstream models see in-sample upstream outputs at train time and out-of-sample outputs at validation/test, that validation thresholds do not correct this, and that out-of-fold training would be the natural fix but is not done here (no new experiments).
- Mention the XGBoost train/validation gap explicitly in the Study 2 discussion.

---

## C4 (MINOR): baseline reproduction vs published metrics

**Verified: what XGuardian publishes** (USENIX Security '26 prepub PDF, Table 3 default ABC split, Sec 5.2; the fetch tool gave section and table numbers but no PDF page numbers):
- Accuracy 0.889, FPR 0.062, Recall 0.889, Precision 0.938, F1 0.907.
- **All metrics are weighted averages** (Sec 5.2, Appendix A Eq. 13). Cheating-class precision, recall and F1 are not reported anywhere in the paper.
- No per-class values appear in Tables 3–8. Table 3's six rotations range from F1 0.890 to 0.924.
- Table 4's full-feature row (0.890 / FPR 0.060 / 0.890 / 0.940 / F1 0.908) does not match Table 3's ABC row, and the text does not explain the gap.
- The Zenodo record (v2) carries a correction: TP and TN were swapped in `round_eval_metrics_stats.py`, so the published "FPR" values were actually support-weighted FDR. The page also lists recomputed confusion counts for six splits (cheating is the positive class).

**Derived cheating-class metrics for the original ABC split** (from the Zenodo v2 counts, read through the fetch tool; `repo/results/abc/zenodo_v2_confusion_derived_metrics.csv`; arithmetic only):

| Split | TN | FP | FN | TP | Cheating precision | Cheating recall | Cheating F1 | Binary FPR |
|---|---|---|---|---|---|---|---|---|
| ABC (train A, val B, test C) | 1,577 | 177 | 31 | 96 | 0.3516 | 0.7559 | 0.4800 | 0.1009 |

- **Yes, cheating-class precision, recall and F1 can be derived** for ABC and for all five other rotations (see the CSV; cheating F1 ranges from 0.255 to 0.543).
- **Consistency check against the paper:** from the same counts, weighted precision 0.9382, weighted recall 0.8894, weighted F1 0.9072 and weighted FDR 0.0618 reproduce Table 3 (0.938, 0.889, 0.907, FPR 0.062). The six weighted F1 values range from 0.890 to 0.924, as in the paper. The class sizes (127 cheating, 1,754 normal for ABC) equal the players in split C of Table 2, so the counts are at player level. The Zenodo page itself does not state the granularity. This is my inference, supported by that match.
- Caveats: the counts come from the Zenodo page, not from rerunning the authors' code. They are the authors' corrected record. They are not our reproduction's counts.
- Aggregation stage: MLP (Table 15) then random forest (Table 16). Whether aggregation inputs are out-of-fold is not stated.

**Directly comparable with our reproduction:** accuracy and the weighted-average precision, recall and F1 (our reproduction reports them; v15 Table 3 columns "Published accuracy 0.889, weighted F1 0.907, script FPR 0.062").
**Not directly comparable:**
- Published FPR (a support-weighted FDR per the Zenodo correction). Our standard FPR = FP/(FP+TN) is reported separately, and `authors_script_fpr` is kept apart.
- Cheating-class precision, recall and F1: **not in the paper**, but derivable from the Zenodo v2 counts (table above). If the manuscript fills the "–" cells, label them "derived from Zenodo v2 confusion counts", not "published".
- The split is the authors' ABC original split, with data in the authors' format. Whether their partitions are player-disjoint is not stated.

**Recommended manuscript changes**
- State once that published metrics are weighted averages and that no published cheating-class metrics exist.
- Cite the Zenodo v2 correction when quoting the published FPR.
- Compare only accuracy and weighted metrics against the published row.
- Mention the Table 3 / Table 4 inconsistency in the original paper only if it affects which number is quoted.

**Remaining step:** compare our reproduction's ABC confusion counts with 1,577 / 177 / 31 / 96. That uses existing files only and I did not do it here.

---

## C5 (MINOR): Study 2 CPU benchmark repetition coverage

**Verified protocol** (`repo/study2/code/bench_stage2.py` header line 14; `bench_queue_stage2.py`):
- LR and XGBoost: 5 timed full passes over 820 player-matches (5,047 eliminations).
- DistilBERT: 1 timed full pass, plus 4 extra repetitions on the first 50 player-matches (`--repeats 1 --repeats_sub 4 --sub_pm 50`).
- The code states the reason: "about 27 min per pass". The measured wall time per pass is 2,098–2,105 s (about 35 min, `wall_s_per_pass`), so the stated ~27 min is an underestimate. I found no separate contemporaneous record of the decision beyond that code comment.

**Per-seed CSV and script (aggregates only, no player identifiers):** `repo/results/study2_cpu_first_pass/first_pass_latency_per_seed.csv` and `repo/study2/analysis/first_pass_latency.py`. They are prepared locally; the GitHub upload is not done yet.

**Verified: first-pass measurements exist for all nine runs** (`bench_pm_total_ms_official.npy`, shape [passes, 820] per-player-match totals in ms; also first element of `total_s_per_pass`). The `.npy` files are in `bench_results_small.zip`, not in the repo.

Matched first-pass comparison (player-match total, median over 820 PMs, mean over seeds; no new measurement):

| Model | First pass only | Reported (median over passes) |
|---|---|---|
| LR | 10.34 ms | 9.89 ms |
| XGBoost | 11.94 ms | 10.86 ms |
| DistilBERT | 1,488.0 ms | 1,488.0 ms (one pass) |

- Matched first-pass ratios: DistilBERT/LR 143.9×, DistilBERT/XGBoost 124.6×. With the multi-pass medians the ratios are 150.3× and 137.0×.
- LR first-pass medians are 2.2–8.3% above the multi-pass medians. XGBoost first-pass medians are 6.4–13.7% above. Pass medians for LR and XGBoost vary by seed, for example seed 17 LR `[10.0, 11.4, 10.7, 9.6, 11.3]` ms.
- Per-elimination first-pass medians cannot be derived, because only per-player-match totals were saved per pass.
- Total seconds per full pass, first pass: DistilBERT 2,097.7 / 2,100.0 / 2,104.2 (seeds 17/42/73); LR 12.1 / 9.9 / 10.8; XGBoost 12.1 / 11.5 / 11.9.
- DistilBERT subset spread: 4 reps over the first 50 PMs give 366.3–374.1 ms per elimination across seeds (CV 0.0034–0.0062). Per-PM data for those subset repetitions was not saved, so they cannot be compared one-to-one with the first pass.
- Machine drift ratios (after/before) are within the 1.25 rule in all nine runs.

**Do not claim** that low seed-to-seed variability shows repetition coverage has no effect. The first-pass vs multi-pass differences above are single-digit to low-teens percent for LR/XGBoost. The DistilBERT ranking would not change, but its absolute value rests on one full pass.

**Recommended manuscript changes**
- Add the matched first-pass ratios (143.9× and 124.6×) beside the headline ratios.
- State that DistilBERT has one full pass plus a 50-PM, 4-repetition spread check.
- Keep "unequal repetition counts" in Limitations.

**Remaining limitation:** LIMITATION. Coverage cannot be equalized without new runs.

---

## C6 (MINOR): code repository and Study 2 library versions

**Verified: current GitHub contents against the reviewer's request.** The repo is populated (155 files). It contains the Study 1 pipeline, benchmark, analysis and test-evaluation scripts, the Study 2 code and results, the supplementary ABC code, and the figure script. See `repo/README.md`, `repo/DATA.md` and `repo/CHECKSUMS.sha256`.

**Not available in the repo** (README "Known gaps"): the aggregation-control script, the split-construction scripts, the cloud analysis cells, trained weights, the original dataset and the authors' original code. There is no license (not yet chosen).

**Study 2 training-time library versions**

| Library | Version | Source |
|---|---|---|
| scikit-learn | **1.6.1** | `_sklearn_version` string inside the pickled `random_forest.joblib` (9 files: 3 seeds × 3 models) and `lr.joblib` (3 files) in Drive `XGuardian_runs/study2/study2_train_v1/`. All 12 report 1.6.1. |
| XGBoost | **3.4.1** | `version` field in the saved `xgb.json` (3 seeds). |
| PyTorch | **2.14.1+cu130** (Tesla T4, CUDA) | `torch`, `gpu`, `device` in the DistilBERT `result.json`. |
| transformers | not recorded | No version field found in logs, manifests or result files. A search of the training folder for `config.json` / `tokenizer_config.json` found no `transformers_version` field that I read. |
| Python | not recorded | A `python3.13` path appears in a warning in the training logs. That is a hint, not a record. |
| NumPy, pandas | not recorded | |

- **Why the sklearn version belongs to training:** a pickle stores the version of the library that wrote it. The seed-17 XGBoost Random Forest has SHA-256 prefix `8c2272eec3b262c0` on Drive, which equals the hash in the training run's `stage2_done.json`, and the LR file `27b8316a0d4cbaee` likewise matches. The benchmark copies carry the same hashes, so they are the same files, not a re-fit.
- Study 1 Random Forests (`study1_runs/seed*/random_forest.joblib`, 24 files) and the ABC and aggregation-control joblibs also report 1.6.1. The benchmark environment file (`bench_reference_env.json`) lists scikit-learn 1.6.1, TensorFlow 2.21.0 and keras-tcn 3.5.6 for Study 1.
- The benchmark-only versions (torch 2.14.1+cpu, xgboost 3.4.1, numpy 2.4.6) are a separate session. They agree with the training stamps for XGBoost and scikit-learn but must stay labelled as benchmark-environment versions.

**Recommended manuscript changes**
- Report scikit-learn 1.6.1, XGBoost 3.4.1 and PyTorch 2.14.1+cu130 (T4), each with its source ("stamped in the saved model/pickle").
- State that the transformers, Python, NumPy and pandas versions were not recorded.

**Remaining limitation:** LIMITATION for transformers, Python, NumPy and pandas.

---

## C7 (MINOR): related-work comparison

Page numbers: only HAWK's source gave pages (arXiv PDF); the others gave section and table numbers (the fetch gave no PDF pages). I did not infer evaluation protocols.

| | BotScreen (USENIX Sec '23, pp. 481–498) | HAWK (IEEE TIFS 2026, vol 21, pp. 240–255; arXiv v2) | AntiCheatPT (IEEE CoG 2025; arXiv 2508.06348) | XGuardian (USENIX Sec '26) |
|---|---|---|---|---|
| Game | CS:GO | CS:GO | CS2 | CS2 (plus HAWK data and Farlight84 for generalization) |
| Target | Aimbot only (Sec 2) | Aimbot and wallhack (Sec I, p.2) | "Cheating"; cheat types not reported | Aim-assist cheats |
| Data | 14 players, 28 deathmatch games, simulated cheaters with Osiris (Sec 5.1.2, Tables 8–9) | Real-world demos, 56,041 players (Intro p.2; Table II p.8) | CS2CD, 795 matches, 90,707 windows (Sec II-A, III-A) | 5EPlay demos, 2,903 matches, 5,486 players, 31,971 windows (Sec 5.1.1, Table 2) |
| Where it runs | Client-side in SGX enclave (Sec 2.3, 3.2) | Server-side on post-game replays (Sec II-C p.3) | Offline on demos | Server-side on post-match demos (Sec 2.3, 5.9) |
| Temporal unit | Fire-centred window, w=20 before + d=10 events (Sec 4.2.1) | Per-tick state sequences; length not reported (Sec IV-B p.4, V-C p.7) | 256 ticks around a kill, 224 before + 32 after (Sec III-A) | 96 ticks around an elimination, 64 before + 32 after (Sec 4.1.2, Fig. 6a) |
| Tick rate | Not stated | Not reported | 64 ticks/s (Sec III-A) | Not stated (implied ≈64) |
| Split | Game-based 7-fold; player-based 12 train / 2 test (Sec 5.1.3, 5.2) | Counts in Table II; method not reported; date-based partitions in Sec VI-G | 70/15/15 by match file (Sec III-C1) | Random thirds of demos (A/B/C), 3-fold rotation (Sec 5.1.1, 5.2); player-disjointness not stated |
| Metrics | Weighted accuracy 0.9764, precision 0.9685, AUC 0.9712 (Table 3); precision, recall and F1 not reported per class | Accuracy, recall, NPV, AUC, FPR (Table IV p.9); precision and F1 not reported | Acc 0.8917, precision 0.8513, recall 0.6313, F1 0.7250, specificity 0.9678, AUC 0.9336 (Table II) | Weighted accuracy 0.889, precision 0.938, recall 0.889, F1 0.907, FPR 0.062 (Table 3) |
| Stated limitations | SGX side channels, small real-world demo (Sec 6, 5.7) | Label noise, about 25% FPR, CS:GO only (Sec VI-B, VII p.13) | Single-kill labeling insufficient, limited comparison (Sec IV, V) | Players without eliminations, non-aim cheats, manual review still needed (Sec 6) |

**Relevance to the factorial questions** (window length, feature set, embedding type)
- Window length: XGuardian studies it in Fig. 6a, with 96 ticks (64+32) chosen. AntiCheatPT uses 256 ticks, BotScreen uses event windows. HAWK does not report its sequence length. No source studies the full factorial of embedding × features × window.
- These papers differ in dataset, game, split and metric. Their headline numbers are not comparable with one another or with ours. A comparison should be qualitative only.

**Recommended manuscript changes:** add a short related-work paragraph or table limited to the rows above, marking unreported items "not reported". Say that the splits differ and that XGuardian's own metrics are weighted averages.

**Limitation:** XGuardian's PDF page numbers were not available through the fetch tool. Cite section and table numbers, or check against the proceedings pages.

---

## Not resolvable from existing files

| Item | Why |
|---|---|
| Collision rate among real accounts (C2) | Needs lossless account IDs. None exist in our files or in the authors' cleaned CSVs. The Zenodo raw archive (20.6 GB) was not downloaded, so its format is unknown. |
| Equal repetition coverage for DistilBERT (C5) | Needs new timing runs. |
| Out-of-fold downstream training (C3) | Needs retraining. |
| transformers, Python, NumPy and pandas training versions (C6) | Not recorded. |
| XGuardian PDF page numbers (C7) | The fetch tool gave section and table numbers only. |

## Sources
- XGuardian, USENIX Security '26: usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_zhang-jiayi.pdf
- Zenodo artifact (v2, correction and confusion counts): zenodo.org/records/18754189
- HAWK: arxiv.org/pdf/2409.14830v2 (published as doi 10.1109/TIFS.2025.3635024)
- AntiCheatPT: arxiv.org/html/2508.06348v1
- BotScreen: softsec.kaist.ac.kr/~sangkilc/papers/choi-usenix23.pdf
