# CPU inference benchmark for ONE trained Study 1 run (v4: full-pipeline, player-match level).
#
# WHAT IS TIMED (per player-match, one elimination at a time, in this order):
#   1 subwindow_construction   standardized [T,F] elimination -> [nsub,6,F] six-tick subwindows
#   2 stage1_embedding_cnn     GRU-CNN or TCN-CNN forward pass on all subwindows of the elimination
#   3 elimination_aggregation  mean/std/min/max of subwindow predictions and features -> 4+4*6*F vector
#   4 elimination_mlp          32-16-1 MLP -> elimination probability
#   5 player_match_aggregation after the LAST elimination: threshold + 3 Random Forest inputs
#   6 random_forest            predict_proba on the 3 inputs + player-match decision threshold
# NOT TIMED (starting point is STANDARDIZED features): raw demo parsing, feature extraction, standardization, file loading,
#   imports, model building and weight loading. Training time is never measured.
# DATA: validation partition only, ALL complete player-matches (never truncated). The test partition is never read.
# CONDITIONS: CPU only (GPU hidden before TensorFlow loads), 1 thread by default (numeric libraries pinned), batch = 1 elimination
#   (all its subwindows in one call), 20 warm-up calls, 5 timed repetitions of the full pass. One process per model.
SCRIPT_VERSION = '4.1.0'  # 4.0.0 first full-pipeline version; 4.1.0 adds workload ID hashes (same IDs across variants) and the script version in the output
import os, sys, json, time, argparse, platform, hashlib
ap = argparse.ArgumentParser()
ap.add_argument('--inputs', required=True); ap.add_argument('--run', required=True); ap.add_argument('--model', choices=['gru', 'tcn'], required=True); ap.add_argument('--dilations', default='1,2,4')
ap.add_argument('--threads', type=int, default=1); ap.add_argument('--warmup', type=int, default=20); ap.add_argument('--repeats', type=int, default=5)
ap.add_argument('--pin_core', type=int, default=-1, help='pin the process to this CPU core (-1 = first allowed core when threads==1, none otherwise; -2 = no pinning)')
ap.add_argument('--max_pm', type=int, default=0, help='SMOKE TEST ONLY: use the first N complete player-matches; the final benchmark leaves this at 0 (all 820)')
ap.add_argument('--tag', default='', help='suffix for the output file names (smoke tests)')
a = ap.parse_args()
# ---- environment control: must happen before numpy / TensorFlow / scikit-learn are imported ----
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'TF_NUM_INTRAOP_THREADS'): os.environ[k] = str(a.threads)
os.environ['TF_NUM_INTEROP_THREADS'] = '1'
pinned = None
if hasattr(os, 'sched_setaffinity') and a.pin_core != -2 and (a.threads == 1 or a.pin_core >= 0):
    allowed = sorted(os.sched_getaffinity(0)); pinned = a.pin_core if a.pin_core >= 0 else allowed[0]; assert pinned in allowed; os.sched_setaffinity(0, {pinned})
import warnings; warnings.filterwarnings('ignore', message='X does not have valid feature names')  # RF was fitted on a DataFrame; the benchmark passes the same 3 columns as an array
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(a.threads); tf.config.threading.set_inter_op_parallelism_threads(1)
assert not tf.config.list_physical_devices('GPU'), 'a GPU is visible; the benchmark must run on CPU'
import joblib, sklearn
from importlib import metadata
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Input, GRU, Dropout, LayerNormalization, Conv1D, BatchNormalization, ReLU, GlobalAveragePooling1D
try:
    from threadpoolctl import threadpool_limits; _tpl = threadpool_limits(limits=a.threads)
except Exception: _tpl = None
def rss_mb():
    for l in open('/proc/self/status'):
        if l.startswith('VmRSS:'): return int(l.split()[1]) / 1024
def hwm_mb():
    for l in open('/proc/self/status'):
        if l.startswith('VmHWM:'): return int(l.split()[1]) / 1024
def steal_jiffies():  # CPU time stolen by the hypervisor (shared-CPU contention indicator), from /proc/stat
    try: f = open('/proc/stat').readline().split(); return int(f[8]), sum(int(x) for x in f[1:9])
    except Exception: return None
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:12]
def ver(p):
    try: return metadata.version(p)
    except Exception: return None
def cpu_info():
    d = {'model_name': None, 'flags_avx2': None, 'flags_avx512f': None, 'mhz_first_core': None}
    try:
        txt = open('/proc/cpuinfo').read(); blk = txt.split('\n\n')[0]
        for l in blk.split('\n'):
            if l.startswith('model name'): d['model_name'] = l.split(':', 1)[1].strip()
            if l.startswith('cpu MHz'): d['mhz_first_core'] = l.split(':', 1)[1].strip()
            if l.startswith('flags'): fl = l.split(':', 1)[1].split(); d['flags_avx2'] = 'avx2' in fl; d['flags_avx512f'] = 'avx512f' in fl
    except Exception: pass
    return d
def cgroup(path):
    try: return open(path).read().strip()
    except Exception: return None
def mem_total_gb():
    try: return round(int(open('/proc/meminfo').readline().split()[1]) / 1024 / 1024, 2)
    except Exception: return None
def os_release():
    try: return dict(l.strip().split('=', 1) for l in open('/etc/os-release') if '=' in l).get('PRETTY_NAME', '').strip('"')
    except Exception: return None
W = 6
rss_baseline = rss_mb()
fz = json.load(open(os.path.join(a.run, 'frozen_params.json'))); F = fz['n_features']; nsub = fz['subwindows_per_elim']; FEATS = fz['features_rf']; thr = fz['elim_threshold']; pm_thr = fz['pm_threshold_val']
assert FEATS == ['binary_true_avg', 'binary_false_avg', 'original_prediction_avg']
DIL = tuple(int(x) for x in a.dilations.split(','))
def build(emb, F):  # identical to study1_pipeline.py
    inp = Input(shape=(W, F))
    if emb == 'gru':
        x = GRU(64, return_sequences=True)(inp); x = LayerNormalization()(x); x = Dropout(0.1)(x)
        x = GRU(32, return_sequences=True)(x); x = LayerNormalization()(x); x = Dropout(0.1)(x)
    else:
        from tcn import TCN
        x = TCN(nb_filters=64, kernel_size=3, dropout_rate=0.1, dilations=DIL, return_sequences=True)(inp)
    for _ in range(3):
        x = Conv1D(64, kernel_size=3, padding='same')(x); x = BatchNormalization()(x); x = ReLU()(x)
    x = GlobalAveragePooling1D()(x); x = Dense(32, activation='relu')(x); x = Dropout(0.1)(x)
    return Model(inp, Dense(1, activation='sigmoid')(x))
f_s1, f_mlp, f_rf = [os.path.join(a.run, n) for n in ('stage1_best.weights.h5', 'elimination_mlp.weights.h5', 'random_forest.joblib')]
model = build(a.model, F); model.load_weights(f_s1)
agg_dim = 4 + 4 * W * F
mlp = tf.keras.Sequential([Dense(32, activation='relu', input_dim=agg_dim), Dropout(0.1), Dense(16, activation='relu'), Dropout(0.1), Dense(1, activation='sigmoid')]); mlp.load_weights(f_mlp)
rf = joblib.load(f_rf); rf.n_jobs = 1
# ---- validation data: ALL complete player-matches, grouped by (steamid, match_id) ----
Xall = np.load(os.path.join(a.inputs, 'val_X.npy')); ids = pd.read_csv(os.path.join(a.inputs, 'val_ids.csv'), dtype={'steamid': str, 'match_id': str})
assert len(Xall) == len(ids) and Xall.shape[2] == F and (Xall.shape[1] - W + 1) == nsub, 'input shape does not match the frozen model'
key = (ids.steamid + '|' + ids.match_id).to_numpy(); groups = pd.Series(np.arange(len(ids))).groupby(key, sort=False).indices; pm_keys = list(pd.unique(key))
if a.max_pm: pm_keys = pm_keys[:a.max_pm]  # whole player-matches only; for smoke tests
pm_idx = [groups[k] for k in pm_keys]; n_pm = len(pm_keys); n_el = int(sum(len(g) for g in pm_idx)); elim_per_pm = np.array([len(g) for g in pm_idx])
if not a.max_pm: assert (n_pm, n_el) == (820, 5047), 'the full validation set must have 820 player-matches / 5,047 eliminations, got %d / %d' % (n_pm, n_el)
assert n_el == sum(len(groups[k]) for k in pm_keys)  # no player-match truncated
flat = [i for g in pm_idx for i in g]; wl_sha = hashlib.sha256('\n'.join(ids.iloc[flat].astype(str).agg('|'.join, axis=1)).encode()).hexdigest()[:16]  # every id column of every benchmarked elimination, in order
pm_sha = hashlib.sha256('\n'.join('%s:%d' % (k, len(g)) for k, g in zip(pm_keys, pm_idx)).encode()).hexdigest()[:16]  # player-match list with elimination counts
def windows(x): return np.ascontiguousarray(sliding_window_view(x[None], W, axis=1).transpose(0, 1, 3, 2))  # [1,nsub,W,F]; subwindows never leave their elimination
def agg_features(Wn, prob):  # identical to study1_pipeline.py
    n = Wn.shape[0]; P = prob.reshape(n, nsub); Fl = Wn.reshape(n, nsub, -1); st = lambda A: np.stack([A.mean(1), A.std(1, ddof=1), A.min(1), A.max(1)], 1)
    return np.concatenate([st(P)] + [st(Fl[:, :, j]) for j in range(Fl.shape[2])], axis=1)
@tf.function
def fwd(z): return model(z, training=False)
@tf.function
def fm(z): return mlp(z, training=False)
STAGES = ['subwindow_construction', 'stage1_embedding_cnn', 'elimination_aggregation', 'elimination_mlp', 'player_match_aggregation', 'random_forest']
pc = time.perf_counter_ns
def run_elimination(x, rec):  # returns the elimination probability; writes 4 stage durations (ns) into rec
    t0 = pc(); Wn = windows(x); t1 = pc()
    p = fwd(tf.constant(Wn.reshape(-1, W, F))).numpy().ravel(); t2 = pc()
    A = agg_features(Wn, p); t3 = pc()
    q = float(fm(tf.constant(A, dtype=tf.float32)).numpy().ravel()[0]); t4 = pc()
    rec[0], rec[1], rec[2], rec[3] = t1 - t0, t2 - t1, t3 - t2, t4 - t3; return q
def run_player_match(idx, rec_el):  # all eliminations of one player-match, then player-match features and Random Forest; returns (score, decision, stage ns[6])
    ps = np.empty(len(idx)); tmp = [0, 0, 0, 0]
    for j, i in enumerate(idx): ps[j] = run_elimination(Xall[i], tmp); rec_el[j, :4] = tmp
    t0 = pc(); b = (ps >= thr); row = np.array([[b.mean(), 1.0 - b.mean(), ps.mean()]]); t1 = pc()
    s = float(rf.predict_proba(row)[0, 1]); dec = s >= pm_thr; t2 = pc()
    return s, dec, t1 - t0, t2 - t1
# ---- timer self-test (units): a known 20 ms sleep must read about 20 ms ----
st_ms = []
for _ in range(5): t = pc(); time.sleep(0.020); st_ms.append((pc() - t) / 1e6)
assert 19.5 < np.median(st_ms) < 24, 'timer unit self-test failed: %s' % st_ms
# ---- machine-speed calibration (fixed numpy workload) to detect drift between processes ----
def calib():
    r = np.random.RandomState(0); A = r.rand(200, 200).astype(np.float32); t = pc()
    for _ in range(200): A @ A
    return (pc() - t) / 1e6
calib(); calib_before = float(np.median([calib() for _ in range(5)]))
# ---- warm-up: 20 full eliminations + 20 Random Forest calls, from the first player-matches (traces tf.functions, fills caches) ----
rss_loaded = rss_mb(); w_idx = [i for g in pm_idx for i in g][:a.warmup]; tmp = [0, 0, 0, 0]
for i in w_idx: run_elimination(Xall[i], tmp)
for _ in range(a.warmup): rf.predict_proba(np.array([[0.1, 0.9, 0.2]]))
rss_warm = rss_mb()
# ---- timed repetitions ----
R = a.repeats; el_ns = np.zeros((R, n_el, 4), dtype=np.int64); pm_ns = np.zeros((R, n_pm, 2), dtype=np.int64); scores = np.zeros((R, n_pm)); decs = np.zeros((R, n_pm), dtype=bool)
off = np.concatenate([[0], np.cumsum(elim_per_pm)]); wall = []; steal = []
for r in range(R):
    s0 = steal_jiffies(); t_wall = pc()
    for m in range(n_pm):
        s, d, ta, tb = run_player_match(pm_idx[m], el_ns[r, off[m]:off[m + 1]]); scores[r, m] = s; decs[r, m] = d; pm_ns[r, m] = (ta, tb)
    wall.append((pc() - t_wall) / 1e9); s1 = steal_jiffies(); steal.append(None if not s0 else (s1[0] - s0[0]) / max(s1[1] - s0[1], 1))
calib_after = float(np.median([calib() for _ in range(5)])); rss_end = rss_mb()
# ---- per-player-match, per-stage times (ms): columns follow STAGES ----
el_ms = el_ns / 1e6; pm_ms = pm_ns / 1e6
stage_pm = np.zeros((R, n_pm, 6))
for m in range(n_pm): stage_pm[:, m, :4] = el_ms[:, off[m]:off[m + 1], :].sum(1)
stage_pm[:, :, 4:] = pm_ms; total_pm = stage_pm.sum(2)  # total inference time of a player-match = all six stages
el_total = el_ms.sum(2)  # [R, n_el]
last_idx = off[1:] - 1; decision_after_last = el_total[:, last_idx] + pm_ms.sum(2)  # latency from the last elimination's arrival to the decision
sum_stage_s = total_pm.sum(1) / 1000  # per repetition
# robust per-item value = median over the repetitions; spread over repetitions is reported separately
tp = np.median(total_pm, 0); te = np.median(el_total, 0); dl = np.median(decision_after_last, 0)
def q(v): return {'mean': float(np.mean(v)), 'median': float(np.median(v)), 'p95': float(np.percentile(v, 95)), 'min': float(np.min(v)), 'max': float(np.max(v))}
if elim_per_pm.std() > 0: slope, icpt = np.polyfit(elim_per_pm, tp, 1); pred = slope * elim_per_pm + icpt; r2 = 1 - np.sum((tp - pred) ** 2) / np.sum((tp - tp.mean()) ** 2)
else: slope = icpt = r2 = float('nan')  # all player-matches have the same number of eliminations (synthetic data only)
# ---- correctness: scores/decisions must match the scores saved at training time (same weights, GPU-trained, CPU-inferred) ----
chk = {}
sv = os.path.join(a.run, 'player_match_val_scores.csv')
if os.path.exists(sv):
    S = pd.read_csv(sv, dtype={'steamid': str, 'match_id': str}); S['k'] = S.steamid + '|' + S.match_id; ref = S.set_index('k').rf_score.reindex(pm_keys)
    assert ref.notna().all(), 'saved player-match scores do not cover the benchmarked player-matches'
    d = np.abs(scores[0] - ref.to_numpy()); chk = {'max_abs_rf_score_diff': float(d.max()), 'n_pm_score_diff_gt_1e-3': int((d > 1e-3).sum()), 'n_pm_decision_mismatch_vs_saved': int((decs[0] != (ref.to_numpy() >= pm_thr)).sum())}
chk['repetitions_identical'] = bool(np.allclose(scores, scores[0], atol=1e-6)); chk['unit_selftest_sleep20ms_median_ms'] = float(np.median(st_ms))
chk['sum_of_stage_times_over_wall_clock'] = [float(s / w) for s, w in zip(sum_stage_s, wall)]  # ~1 means the stage timers cover the whole loop
env = {'cpu': cpu_info(), 'os': os_release(), 'kernel': platform.release(), 'python': platform.python_version(), 'cpu_count_os': os.cpu_count(), 'cpus_allowed': len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None, 'pinned_core': pinned,
       'cgroup_cpu_max': cgroup('/sys/fs/cgroup/cpu.max'), 'cgroup_memory_max': cgroup('/sys/fs/cgroup/memory.max'), 'ram_total_gb': mem_total_gb(), 'loadavg_start': os.getloadavg(),
       'threads': {'requested': a.threads, 'tf_intra': tf.config.threading.get_intra_op_parallelism_threads(), 'tf_inter': tf.config.threading.get_inter_op_parallelism_threads(), 'env': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS')}, 'threadpoolctl_loaded': _tpl is not None, 'rf_n_jobs': rf.n_jobs},
       'gpu_visible': bool(tf.config.list_physical_devices('GPU')), 'tf_enable_onednn_opts_env': os.environ.get('TF_ENABLE_ONEDNN_OPTS'),
       'versions': {'tensorflow': tf.__version__, **{p: ver(p) for p in ('keras', 'keras-tcn', 'numpy', 'pandas', 'scikit-learn', 'joblib', 'scipy', 'threadpoolctl')}}, 'timestamp_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}
res = {'what': 'CPU inference only (no training time). Starts from STANDARDIZED features: raw-data loading and preprocessing are excluded. Validation partition only, all complete player-matches.',
       'benchmark_version': 4, 'script_version': SCRIPT_VERSION, 'model': a.model, 'run': a.run, 'inputs': a.inputs, 'smoke_test_subset': bool(a.max_pm), 'stages': STAGES, 'units': 'milliseconds unless the key says otherwise',
       'settings': {'threads': a.threads, 'batch': '1 elimination per call (all %d six-tick subwindows of the elimination together)' % nsub, 'warmup_eliminations_and_rf_calls': a.warmup, 'timed_repetitions': R, 'timer': 'time.perf_counter_ns', 'per_item_value': 'median over repetitions'},
       'workload': {'elimination_ids_sha256_16': wl_sha, 'player_match_list_sha256_16': pm_sha, 'id_columns': list(ids.columns), 'n_player_matches': n_pm, 'n_eliminations': n_el, 'subwindows_per_elim': nsub, 'n_features': F, 'eliminations_per_player_match': {'mean': float(elim_per_pm.mean()), 'median': float(np.median(elim_per_pm)), 'min': int(elim_per_pm.min()), 'max': int(elim_per_pm.max()), 'p95': float(np.percentile(elim_per_pm, 95))}},
       'latency_per_elimination_ms': q(te),
       'latency_per_elimination_stage_mean_ms': {s: float(np.median(el_ms[:, :, i], 0).mean()) for i, s in enumerate(STAGES[:4])},
       'latency_per_player_match_total_ms': q(tp),
       'latency_per_player_match_stage_mean_ms': {s: float(np.median(stage_pm[:, :, i], 0).mean()) for i, s in enumerate(STAGES)},
       'latency_per_player_match_stage_share': {s: float(np.median(stage_pm[:, :, i], 0).sum() / tp.sum()) for i, s in enumerate(STAGES)},
       'player_match_ms_per_elimination': q(tp / elim_per_pm), 'player_match_total_vs_n_eliminations_fit': {'slope_ms_per_elimination': float(slope), 'intercept_ms_fixed': float(icpt), 'r2': float(r2)},
       'decision_latency_after_last_elimination_ms': q(dl),
       'throughput': {'eliminations_per_s': float(n_el / np.median([el_total[r].sum() / 1000 for r in range(R)])), 'player_matches_per_s': float(n_pm / np.median(sum_stage_s)), 'note': 'single stream, batch of one elimination, one thread; = items / summed stage time'},
       'repetition_spread': {'total_s_per_pass': [float(x) for x in sum_stage_s], 'wall_s_per_pass': [float(x) for x in wall], 'mean_pm_total_ms_per_pass': [float(total_pm[r].mean()) for r in range(R)], 'cv_of_pass_totals': float(np.std(sum_stage_s) / np.mean(sum_stage_s))},
       'model_size': {'params_stage1': int(model.count_params()), 'params_elimination_mlp': int(mlp.count_params()), 'weights_mb_stage1': round(os.path.getsize(f_s1) / 1e6, 3), 'weights_mb_elimination_mlp': round(os.path.getsize(f_mlp) / 1e6, 3), 'random_forest_file_mb': round(os.path.getsize(f_rf) / 1e6, 3),
                      'random_forest_n_trees': len(rf.estimators_), 'random_forest_total_nodes': int(sum(e.tree_.node_count for e in rf.estimators_))},
       'memory_mb': {'rss_after_imports': rss_baseline, 'rss_after_model_and_data_load': rss_loaded, 'rss_after_warmup': rss_warm, 'rss_end': rss_end, 'peak_rss_hwm': hwm_mb(), 'delta_load_over_imports': rss_loaded - rss_baseline, 'delta_peak_over_imports': hwm_mb() - rss_baseline,
                     'note': 'RSS of the whole process, which includes the TensorFlow runtime; compare the deltas between models'},
       'machine_drift': {'calibration_ms_before': calib_before, 'calibration_ms_after': calib_after, 'cpu_steal_fraction_per_pass': steal, 'note': 'calibration = fixed 200 float32 200x200 matmuls; compare across processes to detect speed drift on shared CPUs'},
       'checks': chk, 'frozen': {'elim_threshold': thr, 'pm_threshold_val': pm_thr}, 'hashes_sha256_12': {'stage1': sha(f_s1), 'mlp': sha(f_mlp), 'rf': sha(f_rf), 'bench_cpu.py': sha(os.path.abspath(__file__))}, 'env': env}
sfx = ('_' + a.tag if a.tag else '')
base = os.path.join(a.run, 'cpu_benchmark_v4_threads%d%s' % (a.threads, sfx)); json.dump(res, open(base + '.json', 'w'), indent=1)
rows = []
for m in range(n_pm):
    rows.append({'player_match': pm_keys[m], 'n_eliminations': int(elim_per_pm[m]), 'total_ms': float(tp[m]), 'decision_after_last_ms': float(dl[m]), **{s + '_ms': float(np.median(stage_pm[:, m, i])) for i, s in enumerate(STAGES)}, 'rf_score': float(scores[0, m])})
pd.DataFrame(rows).to_csv(base + '_per_player_match.csv', index=False)
print(json.dumps({k: res[k] for k in ('model', 'smoke_test_subset', 'workload', 'latency_per_elimination_ms', 'latency_per_elimination_stage_mean_ms', 'latency_per_player_match_total_ms', 'latency_per_player_match_stage_mean_ms', 'player_match_total_vs_n_eliminations_fit', 'decision_latency_after_last_elimination_ms', 'throughput', 'repetition_spread', 'model_size', 'memory_mb', 'machine_drift', 'checks')}, indent=1))
