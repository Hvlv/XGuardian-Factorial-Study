# test_eval.py v1.1 (adds --deterministic; scoring path unchanged) (Study 1). Re-applies the FROZEN models and thresholds of the 24 runs to a partition. It trains nothing and tunes nothing.
# Scoring path is identical to study1_pipeline.py (sha12 aecb40867548): windows -> stage-1 embedding model -> per-elimination aggregation -> elimination MLP
# -> elimination threshold -> player-match table -> Random Forest -> player-match threshold.
#   --mode val_repro : applies the frozen models to the VALIDATION partition and compares with the saved validation scores/metrics (script check; no test data).
#   --mode test      : applies them to the TEST partition. Each run is evaluated exactly once; results are written with exclusive-create and never overwritten.
import argparse, os, sys, json, time, hashlib, glob
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
ap = argparse.ArgumentParser()
ap.add_argument('--mode', choices=['val_repro', 'test'], required=True); ap.add_argument('--manifest', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--deterministic', action='store_true'); ap.add_argument('--only', default=''); ap.add_argument('--resume', action='store_true', help='test mode: continue an interrupted evaluation; runs that already have a result are skipped')
a = ap.parse_args()
R = '/content/drive/MyDrive/XGuardian_runs'; I = R + '/inputs_seed17'; W = 6; FEATS = ['binary_true_avg', 'binary_false_avg', 'original_prediction_avg']
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
man = json.load(open(a.manifest)); assert not man['problems'] and man['same_test_partition_all_variants'] and man['n_runs_found'] == 24, 'freeze manifest is not clean'
split = 'val' if a.mode == 'val_repro' else 'test'
os.makedirs(a.out, exist_ok=True)
if a.mode == 'test':
    mk = a.out + '/TEST_EVAL_STARTED.json'
    if os.path.exists(mk) and not a.resume: sys.exit('refusing to start: %s exists (the test evaluation was already started; use --resume only to finish missing runs)' % mk)
    if not os.path.exists(mk): json.dump({'started_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), 'manifest': a.manifest, 'manifest_sha256': sha(a.manifest), 'script_sha256': sha(__file__)}, open(mk, 'x'), indent=1)
import tensorflow as tf
if a.deterministic: tf.config.experimental.enable_op_determinism()
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Dense, Input, GRU, Dropout, LayerNormalization, Conv1D, BatchNormalization, ReLU, GlobalAveragePooling1D
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix, average_precision_score
import joblib
print('TF', tf.__version__, '| devices', [d.name for d in tf.config.list_physical_devices()], flush=True)
def build(emb, F, DIL):
    inp = Input(shape=(W, F))
    if emb == 'gru':
        x = GRU(64, return_sequences=True)(inp); x = LayerNormalization()(x); x = Dropout(0.1)(x)
        x = GRU(32, return_sequences=True)(x); x = LayerNormalization()(x); x = Dropout(0.1)(x)
    else:
        from tcn import TCN
        x = TCN(nb_filters=64, kernel_size=3, dropout_rate=0.1, dilations=tuple(DIL), return_sequences=True)(inp)
    for _ in range(3):
        x = Conv1D(64, kernel_size=3, padding='same')(x); x = BatchNormalization()(x); x = ReLU()(x)
    x = GlobalAveragePooling1D()(x); x = Dense(32, activation='relu')(x); x = Dropout(0.1)(x)
    return Model(inp, Dense(1, activation='sigmoid')(x))
def agg_features(Wn, prob, nsub):
    n = Wn.shape[0]; P = prob.reshape(n, nsub); Fl = Wn.reshape(n, nsub, -1)
    st = lambda A: np.stack([A.mean(1), A.std(1, ddof=1), A.min(1), A.max(1)], 1)
    return np.concatenate([st(P)] + [st(Fl[:, :, j]) for j in range(Fl.shape[2])], axis=1)
def metrics(y, s, thr):
    p = (s >= thr).astype(int); tn, fp, fn, tp = [int(v) for v in confusion_matrix(y, p, labels=[0, 1]).ravel()]
    return {'threshold': float(thr), 'cheating_f1': float(f1_score(y, p, zero_division=0)), 'cheating_precision': float(precision_score(y, p, zero_division=0)), 'cheating_recall': float(recall_score(y, p, zero_division=0)),
            'false_positive_rate': float(fp / (fp + tn)) if (fp + tn) else None, 'accuracy': float(accuracy_score(y, p)), 'weighted_f1': float(f1_score(y, p, average='weighted', zero_division=0)),
            'tn_fp_fn_tp': [tn, fp, fn, tp], 'predicted_cheating': int(p.sum())}
def run_one(key, info):
    d = info['dir']; fp = json.load(open(d + '/frozen_params.json')); res0 = json.load(open(d + '/result.json')); v = '%s_w%d_%s' % (info['model'], info['win'], info['feat']); var = 'w%d_%s' % (info['win'], info['feat'])
    # the frozen artifacts must still be byte-identical to the freeze manifest
    for art in ('stage1_best.weights.h5', 'elimination_mlp.weights.h5', 'random_forest.joblib', 'frozen_params.json', 'result.json'):
        assert sha(d + '/' + art) == info['sha256'][art], ('artifact changed since freeze', key, art)
    X = np.load('%s/%s/%s_X.npy' % (I, var, split)); y = np.load('%s/%s/%s_y.npy' % (I, var, split)); ids = pd.read_csv('%s/%s/%s_ids.csv' % (I, var, split), dtype={'steamid': str, 'match_id': str})
    F = X.shape[2]; nsub = X.shape[1] - W + 1; assert F == fp['n_features'] and nsub == fp['subwindows_per_elim'], 'input shape does not match the frozen run'
    tf.keras.backend.clear_session()
    model = build(info['model'], F, fp['dilations']); model.load_weights(d + '/stage1_best.weights.h5')
    agg = Sequential([Dense(32, activation='relu', input_dim=res0['agg_input_dim']), Dropout(0.1), Dense(16, activation='relu'), Dropout(0.1), Dense(1, activation='sigmoid')]); agg.load_weights(d + '/elimination_mlp.weights.h5')
    rf = joblib.load(d + '/random_forest.joblib')
    Wn = np.ascontiguousarray(sliding_window_view(X, W, axis=1).transpose(0, 1, 3, 2))
    p = model.predict(Wn.reshape(-1, W, F), batch_size=2048, verbose=0).ravel(); A = agg_features(Wn, p, nsub); pe = agg.predict(A, verbose=0).ravel()
    t = pd.DataFrame({'steamid': ids.steamid, 'match_id': ids.match_id, 'isCheater': y, 'p': pe, 'b': (pe >= fp['elim_threshold']).astype(int)})
    P = t.groupby(['steamid', 'match_id']).agg(isCheater=('isCheater', 'first'), bt=('b', 'sum'), tot=('b', 'size'), ps=('p', 'sum')).reset_index()
    P['binary_true_avg'] = P.bt / P.tot; P['binary_false_avg'] = (P.tot - P.bt) / P.tot; P['original_prediction_avg'] = P.ps / P.tot
    s = rf.predict_proba(P[FEATS])[:, 1]; yy = P.isCheater.to_numpy()
    out = {'run': key, 'split': split, 'n_player_match': int(len(P)), 'n_cheating': int(yy.sum()), 'n_elim': int(len(ids)), 'device': [d_.name for d_ in tf.config.list_physical_devices('GPU')] or ['CPU'],
           'at_frozen_val_threshold': metrics(yy, s, fp['pm_threshold_val']), 'at_default_0.5': metrics(yy, s, 0.5), 'average_precision': float(average_precision_score(yy, s)) if yy.sum() else None,
           'n_distinct_scores': int(len(np.unique(s))), 'resumed_run': bool(info['resumes_at_epoch'])}
    P = P.assign(rf_score=s)
    if a.mode == 'val_repro':
        sv = pd.read_csv(d + '/player_match_val_scores.csv', dtype={'steamid': str, 'match_id': str}); mm = P.merge(sv[['steamid', 'match_id', 'rf_score']], on=['steamid', 'match_id'], suffixes=('', '_saved'))
        sv0 = res0['val_tuned_threshold']; mt = out['at_frozen_val_threshold']
        out['repro'] = {'rows_matched': int(len(mm)), 'max_abs_score_diff': float((mm.rf_score - mm.rf_score_saved).abs().max()), 'n_flag_differences': int(((mm.rf_score >= fp['pm_threshold_val']) != (mm.rf_score_saved >= fp['pm_threshold_val'])).sum()),
                        'f1_now_vs_saved': [mt['cheating_f1'], sv0['cheating_f1']], 'confusion_now_vs_saved': [mt['tn_fp_fn_tp'], sv0['confusion_tn_fp_fn_tp']], 'metrics_identical': bool(mt['tn_fp_fn_tp'] == sv0['confusion_tn_fp_fn_tp'])}
    return out, P
rows = []
for key, info in man['runs'].items():
    if a.only and a.only not in key: continue
    base = a.out + '/' + key.replace('/', '__'); rj = base + '.json'
    if os.path.exists(rj): print('already evaluated, skipping:', key, flush=True); rows.append(json.load(open(rj))); continue
    t0 = time.time(); out, P = run_one(key, info); out['eval_seconds'] = time.time() - t0
    P[['steamid', 'match_id', 'isCheater', 'bt', 'tot', 'rf_score']].to_csv(base + '_pm_scores.csv', index=False, mode='x')
    with open(rj, 'x') as f: json.dump(out, f, indent=1)
    rows.append(out); m = out['at_frozen_val_threshold']
    print(key, split, 'n', out['n_player_match'], 'cheat', out['n_cheating'], '| F1 %.3f P %.3f R %.3f FPR %.4f acc %.3f wF1 %.3f | F1@0.5 %.3f' % (m['cheating_f1'], m['cheating_precision'], m['cheating_recall'], m['false_positive_rate'], m['accuracy'], m['weighted_f1'], out['at_default_0.5']['cheating_f1']),
          ('| repro: max|dscore| %.2e, flag diffs %d, metrics identical %s' % (out['repro']['max_abs_score_diff'], out['repro']['n_flag_differences'], out['repro']['metrics_identical'])) if 'repro' in out else '', flush=True)
flat = []
for o in rows:
    for tag, k in (('tuned', 'at_frozen_val_threshold'), ('default0.5', 'at_default_0.5')):
        m = o[k]; flat.append({'run': o['run'], 'threshold_type': tag, 'threshold': m['threshold'], 'n_pm': o['n_player_match'], 'n_cheating': o['n_cheating'], 'f1': m['cheating_f1'], 'precision': m['cheating_precision'], 'recall': m['cheating_recall'],
                               'fpr': m['false_positive_rate'], 'accuracy': m['accuracy'], 'weighted_f1': m['weighted_f1'], 'tn': m['tn_fp_fn_tp'][0], 'fp': m['tn_fp_fn_tp'][1], 'fn': m['tn_fp_fn_tp'][2], 'tp': m['tn_fp_fn_tp'][3], 'resumed_run': o['resumed_run']})
sp = a.out + '/summary_%s.csv' % split
pd.DataFrame(flat).to_csv(sp, index=False); print('summary written:', sp, '| runs:', len(rows))
