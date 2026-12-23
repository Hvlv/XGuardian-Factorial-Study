# ABC test evaluation. Phases: verify | freeze | test.  Frozen (hashed) before test set C is read.
# verify: rebuild each of the 12 trained models, regenerate train/validation player-match tables, compare with the saved result.json and
#         player_match_val_scores.csv, fit the 1-feature forest (authors' rule) on the regenerated TRAIN table. Reads no test file.
# freeze: hash every artifact, input file, code file; write test_freeze.json. Reads no test file content (bytes are hashed only).
# test:   per run, read test set C once, predict with the frozen artifacts and frozen thresholds, write predictions and metrics.
import os, sys, json, hashlib, time
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np, pandas as pd, joblib
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix
R = '/content/drive/MyDrive/XGuardian_runs'; O = R + '/abc_runs'; E = O + '/eval'; C = O + '/code'
SEEDS = [17, 42, 73]; CONFIGS = [('gru', 96, 'full'), ('tcn', 96, 'full'), ('tcn', 48, 'full'), ('tcn', 48, 'reduced')]
W = 6; FEATS = ['binary_true_avg', 'binary_false_avg', 'original_prediction_avg']; F1C = ['original_prediction_avg']
def log(*s): print(time.strftime('%H:%M:%S'), *s, flush=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
def runs():
    for s in SEEDS:
        for m, t, f in CONFIGS: yield s, m, t, f
def rname(s, m, t, f): return 'seed%d_%s_w%d_%s' % (s, m, t, f)
def rdir(s, m, t, f): return '%s/seed%d/%s_w%d_%s' % (O, s, m, t, f)
def vin(t, f): return '%s/abc_inputs/w%d_%s' % (R, t, f)
def tin(t, f): return '%s/abc_inputs_test/w%d_%s' % (R, t, f)
def windows(X): return np.ascontiguousarray(sliding_window_view(X, W, axis=1).transpose(0, 1, 3, 2))
def build(emb, F, DIL):
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Dense, Input, GRU, Dropout, LayerNormalization, Conv1D, BatchNormalization, ReLU, GlobalAveragePooling1D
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
def load_run(s, m, t, f):
    import tensorflow as tf
    from tensorflow.keras.layers import Dense, Dropout
    d = rdir(s, m, t, f); fp = json.load(open(d + '/frozen_params.json')); res = json.load(open(d + '/result.json'))
    F = fp['n_features']; nsub = fp['subwindows_per_elim']
    net = build(m, F, tuple(fp['dilations'])); net.load_weights(d + '/stage1_best.weights.h5')
    agg = tf.keras.Sequential([Dense(32, activation='relu', input_dim=res['agg_input_dim']), Dropout(0.1), Dense(16, activation='relu'), Dropout(0.1), Dense(1, activation='sigmoid')])
    agg.load_weights(d + '/elimination_mlp.weights.h5'); rf = joblib.load(d + '/random_forest.joblib')
    return dict(net=net, agg=agg, rf=rf, fp=fp, res=res, F=F, nsub=nsub, d=d)
def agg_features(Wn, prob, nsub):
    n = Wn.shape[0]; P = prob.reshape(n, nsub); Fl = Wn.reshape(n, nsub, -1)
    st = lambda A: np.stack([A.mean(1), A.std(1, ddof=1), A.min(1), A.max(1)], 1)
    return np.concatenate([st(P)] + [st(Fl[:, :, j]) for j in range(Fl.shape[2])], axis=1)
def elim_probs(M, X):
    Wn = windows(X); p = M['net'].predict(Wn.reshape(-1, W, M['F']), batch_size=2048, verbose=0).ravel()
    A = agg_features(Wn, p, M['nsub']); return M['agg'].predict(A, verbose=0).ravel()
def pm_table(ids, y, prob, thr):
    d = pd.DataFrame({'steamid': ids.steamid, 'match_id': ids.match_id, 'isCheater': y, 'p': prob, 'b': (prob >= thr).astype(int)})
    r = d.groupby(['steamid', 'match_id']).agg(isCheater=('isCheater', 'first'), bt=('b', 'sum'), tot=('b', 'size'), ps=('p', 'sum')).reset_index()
    r['binary_true_avg'] = r.bt / r.tot; r['binary_false_avg'] = (r.tot - r.bt) / r.tot; r['original_prediction_avg'] = r.ps / r.tot; return r
def rd(p): return pd.read_csv(p, dtype={'steamid': str, 'match_id': str})
def load_part(d, part): return np.load('%s/%s_X.npy' % (d, part)), np.load('%s/%s_y.npy' % (d, part)), rd('%s/%s_ids.csv' % (d, part))
def cm(y, p): return [int(v) for v in confusion_matrix(y, p, labels=[0, 1]).ravel()]
def metrics(y, p):
    tn, fp, fn, tp = cm(y, p); n0, n1 = tn + fp, fn + tp
    f0 = fn / (fn + tp) if fn + tp else 0.0; f1_ = fp / (fp + tn) if fp + tn else 0.0
    return {'cheating_precision': float(precision_score(y, p, zero_division=0)), 'cheating_recall': float(recall_score(y, p, zero_division=0)), 'cheating_f1': float(f1_score(y, p, zero_division=0)),
            'accuracy': float(accuracy_score(y, p)), 'fpr': float(f1_), 'authors_weighted_fpr': float((f0 * n0 + f1_ * n1) / (n0 + n1)),
            'weighted_precision': float(precision_score(y, p, average='weighted', zero_division=0)), 'weighted_recall': float(recall_score(y, p, average='weighted', zero_division=0)),
            'weighted_f1': float(f1_score(y, p, average='weighted', zero_division=0)), 'tn_fp_fn_tp': [tn, fp, fn, tp], 'n': int(len(y)), 'n_cheating': int(y.sum()), 'detected': tp, 'missed': fn, 'false_alerts': fp}
def fit_rf1(Ptr, seed):
    cw = dict(zip([0, 1], compute_class_weight('balanced', classes=np.array([0, 1]), y=Ptr.isCheater)))
    rf = RandomForestClassifier(criterion='gini', min_samples_split=10, min_samples_leaf=100, max_features='sqrt', n_estimators=100, class_weight=cw, random_state=seed)
    return rf.fit(Ptr[F1C], Ptr.isCheater)
def phase_verify():
    os.makedirs(E + '/verify', exist_ok=True); allok = True
    for s, m, t, f in runs():
        n = rname(s, m, t, f); vd = '%s/verify/%s' % (E, n)
        if os.path.exists(vd + '/verify.json'): log(n, 'verify already done'); continue
        os.makedirs(vd, exist_ok=True); t0 = time.time(); M = load_run(s, m, t, f); fp = M['fp']; res = M['res']; thr = fp['elim_threshold']; pmt = fp['pm_threshold_val']
        Xtr, ytr, itr = load_part(vin(t, f), 'train'); Xva, yva, iva = load_part(vin(t, f), 'val')
        Ptr = pm_table(itr, ytr, elim_probs(M, Xtr), thr); pe_va = elim_probs(M, Xva); Pva = pm_table(iva, yva, pe_va, thr)
        sv = rd(M['d'] + '/player_match_val_scores.csv'); mg = Pva.merge(sv[['steamid', 'match_id', 'rf_score']], on=['steamid', 'match_id'], how='outer', indicator=True)
        s3 = M['rf'].predict_proba(Pva[FEATS])[:, 1]; Pva = Pva.assign(rf_score=s3)
        mg2 = Pva.merge(sv[['steamid', 'match_id', 'rf_score']], on=['steamid', 'match_id'], suffixes=('', '_saved'))
        v = {'run': n, 'rows_same': bool((mg['_merge'] == 'both').all()), 'n_val_pm': int(len(Pva)), 'val_score_max_abs_diff': float(np.abs(mg2.rf_score - mg2.rf_score_saved).max()),
             'val_score_n_diff_gt_1e-6': int((np.abs(mg2.rf_score - mg2.rf_score_saved) > 1e-6).sum())}
        for key, thr_, P in [('train_default', 0.5, Ptr), ('val_default_0.5', 0.5, Pva), ('val_tuned_threshold', pmt, Pva)]:
            sc = M['rf'].predict_proba(P[FEATS])[:, 1]; mm = metrics(P.isCheater.to_numpy(), (sc >= thr_).astype(int)); sv_ = res[key]
            v[key] = {'recomputed_cm': mm['tn_fp_fn_tp'], 'saved_cm': sv_['confusion_tn_fp_fn_tp'], 'cm_equal': mm['tn_fp_fn_tp'] == sv_['confusion_tn_fp_fn_tp'], 'f1_recomputed': mm['cheating_f1'], 'f1_saved': sv_['cheating_f1']}
        from sklearn.metrics import precision_recall_curve
        pr, rc, th = precision_recall_curve(yva, pe_va)
        f1s = 2 * pr * rc / (pr + rc + 1e-6); v['elim_threshold_recomputed'] = float(th[min(int(np.argmax(f1s)), len(th) - 1)]); v['elim_threshold_frozen'] = thr
        rf1 = fit_rf1(Ptr, s); joblib.dump(rf1, vd + '/random_forest_1feature.joblib'); s1 = rf1.predict_proba(Pva[F1C])[:, 1]
        v['authors_rule_val'] = metrics(Pva.isCheater.to_numpy(), rf1.predict(Pva[F1C])); Ptr.to_csv(vd + '/train_player_match_table.csv', index=False); Pva.to_csv(vd + '/val_player_match_table.csv', index=False)
        v['artifact_pass'] = bool(v['rows_same'] and v['val_score_max_abs_diff'] < 1e-3 and all(v[k]['cm_equal'] for k in ['train_default', 'val_default_0.5', 'val_tuned_threshold']))
        v['seconds'] = time.time() - t0; json.dump(v, open(vd + '/verify.json', 'w'), indent=1); allok &= v['artifact_pass']; log(n, 'verify pass' if v['artifact_pass'] else 'VERIFY DIFFERENCE', 'max|dscore|', v['val_score_max_abs_diff'], 'elim thr', v['elim_threshold_recomputed'], thr)
        import tensorflow as tf; tf.keras.backend.clear_session()
    log('verify phase finished; all pass =', allok)
def phase_freeze():
    vs = {rname(s, m, t, f): json.load(open('%s/verify/%s/verify.json' % (E, rname(s, m, t, f)))) for s, m, t, f in runs()}
    allok = all(v['artifact_pass'] for v in vs.values())
    if not allok and '--force' not in sys.argv: sys.exit('not all runs passed verification: ' + str([k for k, v in vs.items() if not v['artifact_pass']]))
    prot = open(O + '/protocol_frozen.json').read(); fr = {'frozen_at_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), 'verify_all_pass': allok, 'runs': {}, 'inputs': {}, 'code': {}}
    for s, m, t, f in runs():
        n = rname(s, m, t, f); d = rdir(s, m, t, f); a = {k: sha(d + '/' + k) for k in ['stage1_best.weights.h5', 'elimination_mlp.weights.h5', 'random_forest.joblib', 'frozen_params.json', 'result.json', 'player_match_val_scores.csv', 'stage1_done.json']}
        a['random_forest_1feature.joblib'] = sha('%s/verify/%s/random_forest_1feature.joblib' % (E, n)); p = json.load(open(d + '/frozen_params.json'))
        fr['runs'][n] = {'sha256': a, 'elim_threshold': p['elim_threshold'], 'pm_threshold_val': p['pm_threshold_val'], 'verify_max_abs_val_score_diff': vs[n]['val_score_max_abs_diff']}
    for t, f in [(c[1], c[2]) for c in CONFIGS]:
        for part, base in [('train', vin(t, f)), ('val', vin(t, f)), ('test', tin(t, f))]:
            for suf in ['_X.npy', '_y.npy', '_ids.csv']:
                p = '%s/%s%s' % (base, part, suf); h = sha(p); fr['inputs'][p.replace(R + '/', '')] = {'sha256': h, 'in_protocol_frozen_json': h in prot}
    for p in ['abc_test_eval.py', 'abc_test_analyze.py', 'study1_pipeline.py']: fr['code'][p] = sha(C + '/' + p)
    fr['analysis_spec'] = {'bootstrap': 'paired player-cluster (steamid), B=2000, numpy seed 20261214, 95% percentile intervals', 'contrasts': ['TCN96full - GRU96full', 'TCN48full - TCN96full', 'TCN48reduced - TCN48full'],
                           'rules': {'study1': '3-feature forest (saved) with validation-F1 threshold', 'authors': '1-feature forest (original_prediction_avg), fitted on regenerated train table with random_state=seed, predict = probability > 0.5'}}
    import tensorflow, keras, sklearn; fr['versions'] = {'tensorflow': tensorflow.__version__, 'keras': keras.__version__, 'sklearn': sklearn.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}
    json.dump(fr, open(E + '/test_freeze.json', 'w'), indent=1); log('freeze written; verify_all_pass =', allok, '; inputs in protocol_frozen.json:', sum(v['in_protocol_frozen_json'] for v in fr['inputs'].values()), 'of', len(fr['inputs']))
def phase_test():
    fr = json.load(open(E + '/test_freeze.json')); am = json.load(open(E + '/test_freeze_amendment.json')) if os.path.exists(E + '/test_freeze_amendment.json') else {}; assert sha(C + '/abc_test_eval.py') in {fr['code']['abc_test_eval.py'], am.get('abc_test_eval.py_sha256_after')}, 'evaluation code changed after freeze'
    assert fr['code']['abc_test_analyze.py'] == sha(C + '/abc_test_analyze.py'), 'analysis code changed after freeze'
    os.makedirs(E + '/test', exist_ok=True)
    for s, m, t, f in runs():
        n = rname(s, m, t, f); td = '%s/test/%s' % (E, n)
        if os.path.exists(td + '/test_metrics.json'): log(n, 'test already evaluated (test set C is read once per run), skipping'); continue
        d = rdir(s, m, t, f); exp = fr['runs'][n]['sha256']
        for k in ['stage1_best.weights.h5', 'elimination_mlp.weights.h5', 'random_forest.joblib', 'frozen_params.json']: assert sha(d + '/' + k) == exp[k], ('artifact changed', n, k)
        rf1p = '%s/verify/%s/random_forest_1feature.joblib' % (E, n); assert sha(rf1p) == exp['random_forest_1feature.joblib']
        for suf in ['_X.npy', '_y.npy', '_ids.csv']: assert sha('%s/test%s' % (tin(t, f), suf)) == fr['inputs']['abc_inputs_test/w%d_%s/test%s' % (t, f, suf)]['sha256'], 'test file changed'
        os.makedirs(td, exist_ok=True); M = load_run(s, m, t, f); rf1 = joblib.load(rf1p); thr = fr['runs'][n]['elim_threshold']; pmt = fr['runs'][n]['pm_threshold_val']
        with open(E + '/test_access.log', 'a') as lg: lg.write('%s test set C read for %s\n' % (time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), n))
        Xte, yte, ite = load_part(tin(t, f), 'test'); pe = elim_probs(M, Xte); np.save(td + '/elimination_probs.npy', pe.astype(np.float32)); P = pm_table(ite, yte, pe, thr)
        s3 = M['rf'].predict_proba(P[FEATS])[:, 1]; s1 = rf1.predict_proba(P[F1C])[:, 1]; p_s1 = (s3 >= pmt).astype(int); p_au = rf1.predict(P[F1C]).astype(int); assert (p_au == (s1 > 0.5)).all()
        y = P.isCheater.to_numpy(); P = P.assign(rf3_score=s3, pred_study1=p_s1, rf1_score=s1, pred_authors=p_au).drop(columns=['bt', 'ps']); P.to_csv(td + '/pm_predictions.csv', index=False)
        out = {'run': n, 'n_test_player_match': int(len(P)), 'elim_threshold': thr, 'pm_threshold_val': pmt, 'study1_rule': metrics(y, p_s1), 'authors_rule': metrics(y, p_au), 'n_test_eliminations': int(len(pe))}
        json.dump(out, open(td + '/test_metrics.json', 'w'), indent=1); log(n, 'test done | Study1 rule F1 %.4f | authors rule F1 %.4f' % (out['study1_rule']['cheating_f1'], out['authors_rule']['cheating_f1']))
        import tensorflow as tf; tf.keras.backend.clear_session()
    log('test phase finished')
if __name__ == '__main__': {'verify': phase_verify, 'freeze': phase_freeze, 'test': phase_test}[sys.argv[1]]()
