# Diagnostic (v1.0): why can CPU player-match scores differ slightly from the scores saved at training time?
# Re-computes the whole validation pipeline on CPU in two ways and compares both with the saved player_match_val_scores.csv:
#   batch path  = the training pipeline's way (model.predict, batch 2048, all eliminations at once)
#   single path = the benchmark's way (one elimination per call, tf.function)
# Then lists every player-match whose score differs, with its elimination-level probabilities next to the threshold.
# A float64 re-computation of the near-threshold eliminations shows which side of the threshold the "true" value is on.
# Validation data only. Nothing is written except <run>/diag_score_gap_<model>.json.
import os, sys, json, argparse
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
ap = argparse.ArgumentParser(); ap.add_argument('--inputs', required=True); ap.add_argument('--run', required=True); ap.add_argument('--model', choices=['gru', 'tcn'], required=True); ap.add_argument('--dilations', default='1,2,4'); a = ap.parse_args()
import numpy as np, pandas as pd, tensorflow as tf, joblib, warnings
from numpy.lib.stride_tricks import sliding_window_view
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Input, GRU, Dropout, LayerNormalization, Conv1D, BatchNormalization, ReLU, GlobalAveragePooling1D
warnings.filterwarnings('ignore')
W = 6; fz = json.load(open(os.path.join(a.run, 'frozen_params.json'))); F = fz['n_features']; nsub = fz['subwindows_per_elim']; thr = fz['elim_threshold']; pm_thr = fz['pm_threshold_val']; FEATS = fz['features_rf']; DIL = tuple(int(x) for x in a.dilations.split(','))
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
def build_mlp(): return tf.keras.Sequential([Dense(32, activation='relu', input_dim=4 + 4 * W * F), Dropout(0.1), Dense(16, activation='relu'), Dropout(0.1), Dense(1, activation='sigmoid')])
def agg_features(Wn, prob):  # identical to study1_pipeline.py / bench_cpu.py
    n = Wn.shape[0]; P = prob.reshape(n, nsub); Fl = Wn.reshape(n, nsub, -1); st = lambda A: np.stack([A.mean(1), A.std(1, ddof=1), A.min(1), A.max(1)], 1)
    return np.concatenate([st(P)] + [st(Fl[:, :, j]) for j in range(Fl.shape[2])], axis=1)
def windows(X):  # [n,T,F] or [T,F] -> [n,nsub,W,F]; same as bench_cpu.py / study1_pipeline.py
    X = X[None] if X.ndim == 2 else X; return np.ascontiguousarray(sliding_window_view(X, W, axis=1).transpose(0, 1, 3, 2))
X = np.load(os.path.join(a.inputs, 'val_X.npy')); ids = pd.read_csv(os.path.join(a.inputs, 'val_ids.csv'), dtype={'steamid': str, 'match_id': str}); n = len(X)
model = build(a.model, F); model.load_weights(os.path.join(a.run, 'stage1_best.weights.h5')); mlp = build_mlp(); mlp.load_weights(os.path.join(a.run, 'elimination_mlp.weights.h5')); rf = joblib.load(os.path.join(a.run, 'random_forest.joblib')); rf.n_jobs = 1
Wn = windows(X)  # [n,nsub,W,F]
# batch path (training pipeline style)
pb = model.predict(Wn.reshape(-1, W, F), batch_size=2048, verbose=0).ravel(); Ab = agg_features(Wn, pb); qb = mlp.predict(Ab, batch_size=2048, verbose=0).ravel()
# single path (benchmark style, one elimination per call)
fwd = tf.function(lambda z: model(z, training=False)); fm = tf.function(lambda z: mlp(z, training=False))
ps_, As, qs = [], [], []
for i in range(n):
    Wi = windows(X[i]); p = fwd(tf.constant(Wi.reshape(-1, W, F))).numpy().ravel(); A = agg_features(Wi, p); ps_.append(p); As.append(A[0]); qs.append(float(fm(tf.constant(A, dtype=tf.float32)).numpy().ravel()[0]))
ps_ = np.concatenate(ps_); As = np.array(As); qs = np.array(qs)
rep = {'model': a.model, 'run': a.run, 'n_eliminations': n, 'elim_threshold': thr, 'pm_threshold_val': pm_thr,
       'stage1_max_abs_diff_single_vs_batch': float(np.abs(ps_ - pb).max()), 'agg_max_abs_diff': float(np.abs(As - Ab).max()), 'mlp_max_abs_diff': float(np.abs(qs - qb).max()),
       'elim_decisions_differ_single_vs_batch': int(((qs >= thr) != (qb >= thr)).sum()), 'n_elim_within_1e-4_of_threshold': int((np.abs(qb - thr) < 1e-4).sum()), 'n_elim_within_1e-6_of_threshold': int((np.abs(qb - thr) < 1e-6).sum())}
def pm_table(q):
    d = pd.DataFrame({'steamid': ids.steamid, 'match_id': ids.match_id, 'p': q, 'b': (q >= thr).astype(int)})
    r = d.groupby(['steamid', 'match_id']).agg(bt=('b', 'sum'), tot=('b', 'size'), ps=('p', 'sum')).reset_index()
    r['binary_true_avg'] = r.bt / r.tot; r['binary_false_avg'] = (r.tot - r.bt) / r.tot; r['original_prediction_avg'] = r.ps / r.tot; return r
S = pd.read_csv(os.path.join(a.run, 'player_match_val_scores.csv'), dtype={'steamid': str, 'match_id': str})
out = {}
for name, q in (('batch_cpu', qb), ('single_cpu', qs)):
    T = pm_table(q); T['rf_cpu'] = rf.predict_proba(T[FEATS])[:, 1]; M = S.merge(T, on=['steamid', 'match_id'], suffixes=('_saved', '_cpu')); assert len(M) == len(S) == len(T)
    M['d_score'] = (M.rf_score - M.rf_cpu).abs(); M['d_bt'] = (M.bt_saved - M.bt_cpu).abs(); M['d_in'] = (M.original_prediction_avg_saved - M.original_prediction_avg_cpu).abs()
    out[name] = {'n_player_matches': len(M), 'max_abs_score_diff': float(M.d_score.max()), 'n_score_diff_gt_1e-3': int((M.d_score > 1e-3).sum()), 'n_binary_count_differs': int((M.d_bt > 0).sum()), 'max_abs_diff_original_prediction_avg': float(M.d_in.max()),
                 'n_decision_differs_at_pm_threshold': int(((M.rf_score >= pm_thr) != (M.rf_cpu >= pm_thr)).sum()), 'differing_player_matches': M[M.d_score > 1e-3][['steamid', 'match_id', 'tot_saved', 'bt_saved', 'bt_cpu', 'rf_score', 'rf_cpu']].to_dict('records')}
rep['compare_with_saved'] = out
# near-threshold eliminations: float32 CPU values and a float64 re-computation
near = np.where(np.abs(qb - thr) < 1e-3)[0]; rep['n_elim_within_1e-3_of_threshold'] = int(len(near))
tf.keras.backend.set_floatx('float64'); m64 = build(a.model, F); m64.load_weights(os.path.join(a.run, 'stage1_best.weights.h5')); l64 = build_mlp(); l64.load_weights(os.path.join(a.run, 'elimination_mlp.weights.h5'))
rows = []
for i in near:
    Wi = windows(X[i]).astype('float64'); p = m64.predict(Wi.reshape(-1, W, F), verbose=0).ravel(); q64 = float(l64.predict(agg_features(Wi, p), verbose=0).ravel()[0])
    rows.append({'elim_index': int(i), 'steamid': ids.steamid[i], 'match_id': ids.match_id[i], 'q_batch_f32': float(qb[i]), 'q_single_f32': float(qs[i]), 'q_f64': q64, 'distance_f32_to_threshold': float(qb[i] - thr), 'above_thr_batch': bool(qb[i] >= thr), 'above_thr_single': bool(qs[i] >= thr), 'above_thr_f64': bool(q64 >= thr)})
rep['near_threshold_eliminations'] = rows; rep['near_threshold_f64_vs_f32_batch_disagree'] = int(sum(r['above_thr_f64'] != r['above_thr_batch'] for r in rows)); rep['near_threshold_f64_vs_f32_single_disagree'] = int(sum(r['above_thr_f64'] != r['above_thr_single'] for r in rows))
json.dump(rep, open(os.path.join(a.run, 'diag_score_gap_%s.json' % a.model), 'w'), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != 'near_threshold_eliminations'}, indent=1)); print('closest 6 eliminations to threshold:'); [print({k: (round(v, 9) if isinstance(v, float) else v) for k, v in r.items() if k not in ('steamid', 'match_id')}) for r in sorted(rows, key=lambda r: abs(r['distance_f32_to_threshold']))[:6]]
