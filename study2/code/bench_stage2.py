# CPU inference benchmark for ONE trained Study 2 model (Stage 2), aligned with the verified Study 1 v4.1.0 protocol.
# TIMED, per elimination (batch = 1) then per player-match, in this order:
#   1 summary_generation   standardized [96,8] window -> 28 summary values, rounded to 2 dp          (all models)
#   2 text_serialization   28 values -> 'name value ; ...' text                                      (DistilBERT only)
#   3 tokenization         text -> token ids (max_len 256)                                           (DistilBERT only)
#   4 model_inference      LR: standardise + predict_proba | XGBoost: predict_proba | DistilBERT: forward + softmax
#   5 player_match_aggregation  threshold + 3 Random Forest inputs after the LAST elimination
#   6 random_forest        predict_proba on the 3 inputs + player-match threshold
# NOT TIMED: demo parsing, feature extraction, standardisation (start = standardized windows), file loading, imports, model loading, training.
# DATA: validation partition only, ALL 820 player-matches / 5,047 eliminations (asserted). The test partition is never read.
# CONDITIONS (as v4.1.0): CPU only (GPU hidden before the framework loads), 1 thread, process pinned to one core, batch of one elimination, 20 warm-up eliminations + 20 RF calls,
#   one process per model, per-item value = median over repetitions, perf_counter_ns, timer self-test, matmul calibration before/after.
# DOCUMENTED DIFFERENCES FROM v4.1.0: PyTorch/XGBoost/scikit-learn instead of TensorFlow; stage list differs (different pipeline);
#   DistilBERT uses --repeats 1 for the full pass (about 27 min per pass) plus --repeats_sub on the first --sub_pm player-matches for a spread estimate.
SCRIPT_VERSION = '2.0.0-stage2'
import os, sys, json, time, argparse, platform, hashlib
ap = argparse.ArgumentParser()
ap.add_argument('--inputs', required=True); ap.add_argument('--run', required=True, help='model dir, e.g. <out_root>/seed17/lr'); ap.add_argument('--model', choices=['lr', 'xgb', 'bert'], required=True)
ap.add_argument('--threads', type=int, default=1); ap.add_argument('--warmup', type=int, default=20); ap.add_argument('--repeats', type=int, default=5)
ap.add_argument('--repeats_sub', type=int, default=0, help='extra repetitions on the first --sub_pm player-matches (DistilBERT spread estimate)'); ap.add_argument('--sub_pm', type=int, default=50)
ap.add_argument('--pin_core', type=int, default=-1); ap.add_argument('--max_pm', type=int, default=0, help='SMOKE TEST ONLY'); ap.add_argument('--tag', default='')
a = ap.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ['TOKENIZERS_PARALLELISM'] = 'false'
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[k] = str(a.threads)
pinned = None
if hasattr(os, 'sched_setaffinity') and a.pin_core != -2 and (a.threads == 1 or a.pin_core >= 0):
    allowed = sorted(os.sched_getaffinity(0)); pinned = a.pin_core if a.pin_core >= 0 else allowed[0]; assert pinned in allowed; os.sched_setaffinity(0, {pinned})
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib, sklearn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage2_lib import summarize, canonical, to_text, feature_names, sha256_file
from importlib import metadata
try:
    from threadpoolctl import threadpool_limits; _tpl = threadpool_limits(limits=a.threads)
except Exception: _tpl = None
if a.model == 'bert':
    import torch; torch.set_num_threads(a.threads); torch.set_num_interop_threads(1); assert not torch.cuda.is_available(), 'a GPU is visible'
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
if a.model == 'xgb':
    import xgboost as xgb
def rss_mb():
    for l in open('/proc/self/status'):
        if l.startswith('VmRSS:'): return int(l.split()[1]) / 1024
def hwm_mb():
    for l in open('/proc/self/status'):
        if l.startswith('VmHWM:'): return int(l.split()[1]) / 1024
def steal_jiffies():
    try: f = open('/proc/stat').readline().split(); return int(f[8]), sum(int(x) for x in f[1:9])
    except Exception: return None
def ver(p):
    try: return metadata.version(p)
    except Exception: return None
def cpu_info():
    d = {'model_name': None, 'flags_avx2': None, 'flags_avx512f': None, 'mhz_first_core': None}
    try:
        for l in open('/proc/cpuinfo').read().split('\n\n')[0].split('\n'):
            if l.startswith('model name'): d['model_name'] = l.split(':', 1)[1].strip()
            if l.startswith('cpu MHz'): d['mhz_first_core'] = l.split(':', 1)[1].strip()
            if l.startswith('flags'): fl = l.split(':', 1)[1].split(); d['flags_avx2'] = 'avx2' in fl; d['flags_avx512f'] = 'avx512f' in fl
    except Exception: pass
    return d
def cgroup(p):
    try: return open(p).read().strip()
    except Exception: return None
rss_baseline = rss_mb()
fz = json.load(open(os.path.join(a.run, 'frozen_params.json'))); FEATS = fz['features_rf']; thr = fz['elim_threshold']; pm_thr = fz['pm_threshold_val']; fire_thr = fz['fingerprints']['fire_threshold']
assert FEATS == ['binary_true_avg', 'binary_false_avg', 'original_prediction_avg']; names = feature_names()
rf = joblib.load(os.path.join(a.run, 'random_forest.joblib')); rf.n_jobs = 1
if a.model == 'lr':
    f_model = os.path.join(a.run, 'lr.joblib'); o = joblib.load(f_model); sc, lrm = o['scaler'], o['model']
    mean_, scale_, coef, icpt0 = sc.mean_, sc.scale_, lrm.coef_, lrm.intercept_
    def infer(z): return float(lrm.predict_proba(sc.transform(z))[0, 1])
elif a.model == 'xgb':
    f_model = os.path.join(a.run, 'xgb.json'); xm = xgb.XGBClassifier(); xm.load_model(f_model); xm.set_params(n_jobs=1)
    def infer(z): return float(xm.predict_proba(z)[0, 1])
else:
    f_model = os.path.join(a.run, 'bert_best.pt'); tok = AutoTokenizer.from_pretrained(os.path.join(a.run, 'tokenizer'))
    bm = AutoModelForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2); bm.load_state_dict(torch.load(f_model, map_location='cpu')); bm.eval()
    def infer(enc):
        with torch.inference_mode(): return float(torch.softmax(bm(**enc).logits, -1)[0, 1])
Xall = np.load(os.path.join(a.inputs, 'val_X.npy')); ids = pd.read_csv(os.path.join(a.inputs, 'val_ids.csv'), dtype={'steamid': str, 'match_id': str}); assert len(Xall) == len(ids)
key = (ids.steamid + '|' + ids.match_id).to_numpy(); groups = pd.Series(np.arange(len(ids))).groupby(key, sort=False).indices; pm_keys = list(pd.unique(key))
if a.max_pm: pm_keys = pm_keys[:a.max_pm]
pm_idx = [groups[k] for k in pm_keys]; n_pm = len(pm_keys); n_el = int(sum(len(g) for g in pm_idx)); elim_per_pm = np.array([len(g) for g in pm_idx])
if not a.max_pm: assert (n_pm, n_el) == (820, 5047), 'full validation set must be 820 / 5,047, got %d / %d' % (n_pm, n_el)
flat = [i for g in pm_idx for i in g]; wl_sha = hashlib.sha256('\n'.join(ids.iloc[flat].astype(str).agg('|'.join, axis=1)).encode()).hexdigest()[:16]
pm_sha = hashlib.sha256('\n'.join('%s:%d' % (k, len(g)) for k, g in zip(pm_keys, pm_idx)).encode()).hexdigest()[:16]
pc = time.perf_counter_ns
STAGES = ['summary_generation', 'text_serialization', 'tokenization', 'model_inference', 'player_match_aggregation', 'random_forest']
def run_elimination(x, rec):  # x: [96,8]; writes 4 stage durations (ns); returns the elimination probability
    t0 = pc(); row = canonical(summarize(x[None], fire_thr)); t1 = pc()
    if a.model == 'bert':
        txt = to_text(row[0], names); t2 = pc(); enc = tok(txt, truncation=True, max_length=256, return_tensors='pt'); t3 = pc()
        q = infer(enc); t4 = pc()
    else:
        t2 = t3 = t1; q = infer(row); t4 = pc()
    rec[0], rec[1], rec[2], rec[3] = t1 - t0, t2 - t1, t3 - t2, t4 - t3; return q
def run_pm(idx, rec_el):
    ps = np.empty(len(idx)); tmp = [0, 0, 0, 0]
    for j, i in enumerate(idx): ps[j] = run_elimination(Xall[i], tmp); rec_el[j, :4] = tmp
    t0 = pc(); b = (ps >= thr); row = np.array([[b.mean(), 1.0 - b.mean(), ps.mean()]]); t1 = pc()
    s = float(rf.predict_proba(row)[0, 1]); dec = s >= pm_thr; t2 = pc()
    return s, dec, t1 - t0, t2 - t1
st_ms = []
for _ in range(5): t = pc(); time.sleep(0.020); st_ms.append((pc() - t) / 1e6)
assert 19.5 < np.median(st_ms) < 24, 'timer self-test failed: %s' % st_ms
def calib():
    r = np.random.RandomState(0); A = r.rand(200, 200).astype(np.float32); t = pc()
    for _ in range(200): A @ A
    return (pc() - t) / 1e6
calib(); calib_before = float(np.median([calib() for _ in range(5)]))
rss_loaded = rss_mb(); w_idx = flat[:a.warmup]; tmp = [0, 0, 0, 0]
for i in w_idx: run_elimination(Xall[i], tmp)
for _ in range(a.warmup): rf.predict_proba(np.array([[0.1, 0.9, 0.2]]))
rss_warm = rss_mb()
def timed_pass(sel):  # sel: list of player-match positions; returns el_ns [n_el,4], pm_ns [n,2], scores, decs, wall_s, steal
    idxs = [pm_idx[m] for m in sel]; ne = sum(len(g) for g in idxs); el = np.zeros((ne, 4), dtype=np.int64); pmn = np.zeros((len(sel), 2), dtype=np.int64); sc_ = np.zeros(len(sel)); dc = np.zeros(len(sel), dtype=bool); o = 0
    s0 = steal_jiffies(); tw = pc()
    for k, g in enumerate(idxs):
        s, d, ta, tb = run_pm(g, el[o:o + len(g)]); sc_[k] = s; dc[k] = d; pmn[k] = (ta, tb); o += len(g)
    s1 = steal_jiffies(); return el, pmn, sc_, dc, (pc() - tw) / 1e9, (None if not s0 else (s1[0] - s0[0]) / max(s1[1] - s0[1], 1))
R = a.repeats; allm = list(range(n_pm)); passes = [timed_pass(allm) for _ in range(R)]
sub_passes = [timed_pass(allm[:a.sub_pm]) for _ in range(a.repeats_sub)] if a.repeats_sub else []
calib_after = float(np.median([calib() for _ in range(5)])); rss_end = rss_mb()
el_ms = np.stack([p[0] for p in passes]) / 1e6; pm_ms = np.stack([p[1] for p in passes]) / 1e6; scores = np.stack([p[2] for p in passes]); decs = np.stack([p[3] for p in passes]); wall = [p[4] for p in passes]; steal = [p[5] for p in passes]
off = np.concatenate([[0], np.cumsum(elim_per_pm)]); stage_pm = np.zeros((R, n_pm, 6))
for m in range(n_pm): stage_pm[:, m, :4] = el_ms[:, off[m]:off[m + 1], :].sum(1)
stage_pm[:, :, 4:] = pm_ms; total_pm = stage_pm.sum(2); el_total = el_ms.sum(2); last_idx = off[1:] - 1; decision_after_last = el_total[:, last_idx] + pm_ms.sum(2)
sum_stage_s = total_pm.sum(1) / 1000; tp = np.median(total_pm, 0); te = np.median(el_total, 0); dl = np.median(decision_after_last, 0)
model_only = np.median(el_ms[:, :, 3], 0)
def q(v): return {'mean': float(np.mean(v)), 'median': float(np.median(v)), 'p95': float(np.percentile(v, 95)), 'min': float(np.min(v)), 'max': float(np.max(v))}
slope, icpt = np.polyfit(elim_per_pm, tp, 1); r2 = 1 - np.sum((tp - (slope * elim_per_pm + icpt)) ** 2) / np.sum((tp - tp.mean()) ** 2)
chk = {}; sv = os.path.join(a.run, 'player_match_val_scores.csv')
if os.path.exists(sv):
    S = pd.read_csv(sv, dtype={'steamid': str, 'match_id': str}); S['k'] = S.steamid + '|' + S.match_id; ref = S.set_index('k').rf_score.reindex(pm_keys); assert a.max_pm or ref.notna().all(), 'saved scores do not cover the benchmarked player-matches'
    ok = ref.notna().to_numpy(); d = np.abs(scores[0][ok] - ref.to_numpy()[ok]); chk = {'n_compared': int(ok.sum()), 'max_abs_rf_score_diff_vs_saved': float(d.max()) if ok.any() else None, 'n_pm_score_diff_gt_1e-3': int((d > 1e-3).sum()), 'n_pm_decision_mismatch_vs_saved': int((decs[0][ok] != (ref.to_numpy()[ok] >= pm_thr)).sum())}
chk['repetitions_identical'] = bool(np.allclose(scores, scores[0], atol=1e-6)); chk['unit_selftest_sleep20ms_median_ms'] = float(np.median(st_ms)); chk['sum_of_stage_times_over_wall_clock'] = [float(s / w) for s, w in zip(sum_stage_s, wall)]
sub = None
if sub_passes:
    st = np.stack([p[0].sum(1) / 1e6 for p in sub_passes]); sub = {'n_pm': a.sub_pm, 'repetitions': len(sub_passes), 'median_ms_per_elimination_by_rep': [float(np.median(x)) for x in st], 'cv_of_rep_medians': float(np.std([np.median(x) for x in st]) / np.mean([np.median(x) for x in st]))}
env = {'cpu': cpu_info(), 'kernel': platform.release(), 'python': platform.python_version(), 'cpu_count_os': os.cpu_count(), 'cpus_allowed': len(os.sched_getaffinity(0)), 'pinned_core': pinned, 'cgroup_cpu_max': cgroup('/sys/fs/cgroup/cpu.max'), 'cgroup_memory_max': cgroup('/sys/fs/cgroup/memory.max'),
       'loadavg_start': os.getloadavg(), 'threads': {'requested': a.threads, 'torch': (torch.get_num_threads() if a.model == 'bert' else None), 'env': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}, 'threadpoolctl_loaded': _tpl is not None, 'rf_n_jobs': rf.n_jobs},
       'gpu_visible': bool(a.model == 'bert' and torch.cuda.is_available()), 'versions': {p: ver(p) for p in ('torch', 'transformers', 'tokenizers', 'xgboost', 'scikit-learn', 'numpy', 'pandas', 'joblib', 'scipy', 'threadpoolctl')}, 'timestamp_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}
nparams = int(sum(p.numel() for p in bm.parameters())) if a.model == 'bert' else (int(coef.size + icpt0.size) if a.model == 'lr' else int(len(xm.get_booster().get_dump())))
res = {'what': 'CPU inference only (no training). Starts from STANDARDIZED windows. Validation partition only, all complete player-matches.', 'benchmark_family': 'Study 2, aligned with Study 1 v4.1.0', 'script_version': SCRIPT_VERSION, 'model': a.model, 'run': a.run, 'inputs': a.inputs, 'smoke_test_subset': bool(a.max_pm),
       'stages': STAGES, 'units': 'milliseconds unless the key says otherwise',
       'settings': {'threads': a.threads, 'batch': '1 elimination per call', 'warmup_eliminations_and_rf_calls': a.warmup, 'timed_repetitions_full_pass': R, 'extra_repetitions_subset': a.repeats_sub, 'timer': 'time.perf_counter_ns', 'per_item_value': 'median over repetitions'},
       'workload': {'elimination_ids_sha256_16': wl_sha, 'player_match_list_sha256_16': pm_sha, 'id_columns': list(ids.columns), 'n_player_matches': n_pm, 'n_eliminations': n_el, 'eliminations_per_player_match': {'mean': float(elim_per_pm.mean()), 'median': float(np.median(elim_per_pm)), 'min': int(elim_per_pm.min()), 'max': int(elim_per_pm.max())}},
       'latency_per_elimination_ms': q(te), 'latency_per_elimination_model_only_ms': q(model_only),
       'latency_per_elimination_stage_mean_ms': {s: float(np.median(el_ms[:, :, i], 0).mean()) for i, s in enumerate(STAGES[:4])},
       'latency_per_player_match_total_ms': q(tp), 'latency_per_player_match_stage_mean_ms': {s: float(np.median(stage_pm[:, :, i], 0).mean()) for i, s in enumerate(STAGES)},
       'latency_per_player_match_stage_share': {s: float(np.median(stage_pm[:, :, i], 0).sum() / tp.sum()) for i, s in enumerate(STAGES)}, 'player_match_total_vs_n_eliminations_fit': {'slope_ms_per_elimination': float(slope), 'intercept_ms_fixed': float(icpt), 'r2': float(r2)},
       'decision_latency_after_last_elimination_ms': q(dl), 'throughput': {'eliminations_per_s': float(n_el / np.median([el_total[r].sum() / 1000 for r in range(R)])), 'player_matches_per_s': float(n_pm / np.median(sum_stage_s))},
       'repetition_spread': {'total_s_per_pass': [float(x) for x in sum_stage_s], 'wall_s_per_pass': [float(x) for x in wall], 'cv_of_pass_totals': float(np.std(sum_stage_s) / np.mean(sum_stage_s))}, 'subset_repetitions': sub,
       'model_size': {'parameters_or_trees': nparams, 'model_file_mb': round(os.path.getsize(f_model) / 1e6, 3), 'random_forest_file_mb': round(os.path.getsize(os.path.join(a.run, 'random_forest.joblib')) / 1e6, 3)},
       'memory_mb': {'rss_after_imports': rss_baseline, 'rss_after_model_and_data_load': rss_loaded, 'rss_after_warmup': rss_warm, 'rss_end': rss_end, 'peak_rss_hwm': hwm_mb(), 'delta_load_over_imports': rss_loaded - rss_baseline, 'delta_peak_over_imports': hwm_mb() - rss_baseline},
       'machine_drift': {'calibration_ms_before': calib_before, 'calibration_ms_after': calib_after, 'calibration_ratio_after_over_before': calib_after / calib_before, 'cpu_steal_fraction_per_pass': steal},
       'checks': chk, 'frozen': {'elim_threshold': thr, 'pm_threshold_val': pm_thr, 'fire_threshold': fire_thr}, 'hashes_sha256_16': {'model': sha256_file(f_model), 'rf': sha256_file(os.path.join(a.run, 'random_forest.joblib')), 'bench_stage2.py': sha256_file(os.path.abspath(__file__))}, 'env': env}
sfx = ('_' + a.tag if a.tag else ''); out = os.path.join(a.run, 'bench_cpu%s.json' % sfx)
assert not os.path.exists(out), 'refusing to overwrite ' + out
json.dump(res, open(out, 'w'), indent=1); np.save(os.path.join(a.run, 'bench_pm_total_ms%s.npy' % sfx), total_pm.astype(np.float32))
print('ok', a.model, 'elim median %.3f ms | pm median %.2f ms | calib ratio %.2f | checks %s' % (res['latency_per_elimination_ms']['median'], res['latency_per_player_match_total_ms']['median'], calib_after / calib_before, chk))
