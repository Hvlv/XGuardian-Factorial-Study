# Study 1 pipeline v2. Only the embedding (gru|tcn) and the prepared input variant change; the CNN head,
# elimination-level MLP and player-match Random Forest are identical for every configuration.
# The test partition is never read (no test code path). Test inference is a separate, one-time step after freeze.
import argparse, os, json, time, random
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
ap = argparse.ArgumentParser()
ap.add_argument('--inputs'); ap.add_argument('--model', choices=['gru', 'tcn']); ap.add_argument('--seed', type=int, default=17)
ap.add_argument('--out'); ap.add_argument('--epochs', type=int, default=500); ap.add_argument('--agg_epochs', type=int, default=500)
ap.add_argument('--dilations', default='1,2,4', help='TCN dilation schedule; Study 1 final = 1,2,4 (adaptation of the authors standalone TCN, default 1..32)')
ap.add_argument('--patience', type=int, default=50, help='stage-1 early stopping patience (authors: 50)')
ap.add_argument('--deterministic', action='store_true', help='enable TensorFlow op determinism')
ap.add_argument('--pilot_pm', type=int, default=0, help='pilot: player-matches per class from train (balanced); evaluates on half of sampled val')
ap.add_argument('--pm_frac', type=float, default=0, help='check: fraction of train player-matches, stratified, natural class ratio; full validation')
ap.add_argument('--verify_agg', action='store_true')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed)
import tensorflow as tf
tf.keras.utils.set_random_seed(a.seed)  # seeds Python, NumPy and TensorFlow together
if a.deterministic: tf.config.experimental.enable_op_determinism()
from tensorflow.keras import backend as K
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Input, GRU, Dropout, LayerNormalization, Conv1D, BatchNormalization, ReLU, GlobalAveragePooling1D
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, f1_score, accuracy_score, confusion_matrix, average_precision_score
from sklearn.ensemble import RandomForestClassifier
import joblib
W = 6
t0 = time.time(); T = {}
def log(*s): print(*s, flush=True)
def F1_Score(y_true, y_pred):  # authors' Keras metric, kept for parity; logged only, never used for selection
    y_true = K.cast(y_true, 'float32')
    tp = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    prec = tp / (K.sum(K.round(K.clip(y_pred, 0, 1))) + K.epsilon()); rec = tp / (K.sum(K.round(K.clip(y_true, 0, 1))) + K.epsilon())
    return 2 * ((prec * rec) / (prec + rec + K.epsilon()))
def load(p):
    assert p in ('train', 'val'), 'only train and val partitions may be read'  # the test partition is never read by this script
    d = os.path.join(a.inputs, ''); ids = pd.read_csv(d + p + '_ids.csv', dtype={'steamid': str, 'match_id': str})
    return np.load(d + p + '_X.npy'), np.load(d + p + '_y.npy'), ids
def pm_key(ids): return ids.steamid + '|' + ids.match_id
def sample_pm(X, y, ids, n_per_class, rng):
    k = pm_key(ids); g = pd.DataFrame({'k': k, 'y': y}).groupby('k').y.first()
    keep = np.concatenate([rng.choice(g.index[g == c].to_numpy(), min(n_per_class, int((g == c).sum())), replace=False) for c in (0, 1)])
    m = k.isin(set(keep)).to_numpy(); return X[m], y[m], ids[m].reset_index(drop=True)
def sample_frac(X, y, ids, frac, rng):  # stratified by player-match label, keeps the natural class ratio
    k = pm_key(ids); g = pd.DataFrame({'k': k, 'y': y}).groupby('k').y.first()
    keep = np.concatenate([rng.choice(g.index[g == c].to_numpy(), max(1, int(round(frac * (g == c).sum()))), replace=False) for c in (0, 1)])
    m = k.isin(set(keep)).to_numpy(); return X[m], y[m], ids[m].reset_index(drop=True)
rng = np.random.RandomState(a.seed)
Xtr, ytr, itr = load('train'); Xva, yva, iva = load('val'); Xte = None
if a.pilot_pm:
    Xtr, ytr, itr = sample_pm(Xtr, ytr, itr, a.pilot_pm, rng); Xva, yva, iva = sample_pm(Xva, yva, iva, a.pilot_pm, rng)
    k = pm_key(iva); u = pd.Series(k.unique()); h = set(rng.choice(u, len(u) // 2, replace=False)); mh = k.isin(h).to_numpy()
    Xte, yte, ite = Xva[mh], yva[mh], iva[mh].reset_index(drop=True); Xva, yva, iva = Xva[~mh], yva[~mh], iva[~mh].reset_index(drop=True)
elif a.pm_frac:
    Xtr, ytr, itr = sample_frac(Xtr, ytr, itr, a.pm_frac, rng)
log('partitions', Xtr.shape, Xva.shape, 'train player-matches', pm_key(itr).nunique(), 'val player-matches', pm_key(iva).nunique())
F = Xtr.shape[2]; nsub = Xtr.shape[1] - W + 1
def windows(X):  # [n,T,F] -> [n,nsub,W,F]; sub-windows never leave their elimination
    return np.ascontiguousarray(sliding_window_view(X, W, axis=1).transpose(0, 1, 3, 2))
DIL = tuple(int(x) for x in a.dilations.split(','))
def build(emb, F):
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
Wtr, Wva = windows(Xtr), windows(Xva)
ytr_w = np.repeat(ytr, nsub); yva_w = np.repeat(yva, nsub)
Wtr_f, Wva_f = Wtr.reshape(-1, W, F), Wva.reshape(-1, W, F)
cw = dict(zip([0, 1], compute_class_weight('balanced', classes=np.array([0, 1]), y=ytr_w)))
model = build(a.model, F)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy', F1_Score, tf.keras.metrics.Precision(), tf.keras.metrics.Recall()])
n_params = int(model.count_params()); log('embedding', a.model, 'dilations', DIL if a.model == 'tcn' else None, 'params', n_params)
best = os.path.join(a.out, 'stage1_best.weights.h5')
RES = os.path.join(a.out, 'resume'); os.makedirs(RES, exist_ok=True); STATE = os.path.join(RES, 'state.json'); DONE = os.path.join(a.out, 'stage1_done.json')
def atomic(path, writer):
    tmp = path + '.tmp'; writer(tmp); os.replace(tmp, path)
ck = ModelCheckpoint(best, monitor='val_loss', save_best_only=True, save_weights_only=True, mode='min')
rl = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=20, min_lr=0.0001)
es = EarlyStopping(monitor='val_loss', patience=a.patience, verbose=1)
class Resume(tf.keras.callbacks.Callback):
    # Placed LAST so its on_train_begin runs after the other callbacks reset their state, and its on_epoch_end after they updated it.
    def __init__(self, st): super().__init__(); self.st = st; self.hist = list(st['history']) if st else []; self.cum = st['cum_train_s'] if st else 0.0; self.t = 0
    def on_train_begin(self, logs=None):
        if self.st:
            es.wait, es.best, es.best_epoch = self.st['es_wait'], self.st['es_best'], self.st['es_best_epoch']
            rl.wait, rl.best, rl.cooldown_counter = self.st['rl_wait'], self.st['rl_best'], self.st['rl_cooldown']; ck.best = self.st['ck_best']
            lr = float(self.model.optimizer.learning_rate.numpy()); assert abs(lr - self.st['lr']) < 1e-12, ('learning rate not restored', lr, self.st['lr'])
            log('RESUMED at epoch', self.st['epoch'], '| early-stopping wait', es.wait, 'of', es.patience, '| best val_loss', es.best, '| lr', lr)
    def on_epoch_begin(self, epoch, logs=None): self.t = time.time()
    def on_epoch_end(self, epoch, logs=None):
        self.cum += time.time() - self.t; h = {k: float(v) for k, v in (logs or {}).items()}; h['epoch'] = epoch + 1; self.hist.append(h)
        self.model.save_weights(os.path.join(RES, 'last.tmp.weights.h5')); os.replace(os.path.join(RES, 'last.tmp.weights.h5'), os.path.join(RES, 'last.weights.h5'))
        ov = {'v%d' % i: v.numpy() for i, v in enumerate(self.model.optimizer.variables)}; np.savez(os.path.join(RES, 'optimizer.tmp.npz'), **ov); os.replace(os.path.join(RES, 'optimizer.tmp.npz'), os.path.join(RES, 'optimizer.npz'))
        st = {'epoch': epoch + 1, 'es_wait': int(es.wait), 'es_best': None if es.best is None else float(es.best), 'es_best_epoch': int(es.best_epoch), 'rl_wait': int(rl.wait),
              'rl_best': None if rl.best is None else float(rl.best), 'rl_cooldown': int(rl.cooldown_counter), 'ck_best': None if ck.best is None else float(ck.best),
              'lr': float(self.model.optimizer.learning_rate.numpy()), 'stop_training': bool(self.model.stop_training), 'history': self.hist, 'cum_train_s': self.cum,
              'resumes': self.st['resumes'] if self.st else []}
        atomic(STATE, lambda p: json.dump(st, open(p, 'w')))  # state.json is the commit marker, written last
st = None; resumes = []; hist_all = []
if os.path.exists(DONE):
    d = json.load(open(DONE)); log('stage 1 already complete:', d); hist_all = d['history']; cum = d['cum_train_s']; resumes = d['resumes']; best_epoch = d['best_epoch']
else:
    init_ep = 0
    if os.path.exists(STATE):
        st = json.load(open(STATE)); init_ep = st['epoch']; resumes = st['resumes'] + [init_ep]; st['resumes'] = resumes
        model.load_weights(os.path.join(RES, 'last.weights.h5')); model.optimizer.build(model.trainable_variables); z = np.load(os.path.join(RES, 'optimizer.npz')); ov = model.optimizer.variables
        assert len(ov) == len(z.files) and all(tuple(v.shape) == z['v%d' % i].shape for i, v in enumerate(ov)), 'optimizer state mismatch'
        for i, v in enumerate(ov): v.assign(z['v%d' % i])
        tf.keras.utils.set_random_seed(a.seed * 1000 + init_ep)  # data shuffling after a resume is reseeded; an interrupted run is not bit-identical to an uninterrupted one
    rs = Resume(st)
    if st and (st['stop_training'] or init_ep >= a.epochs): log('stage 1 had already stopped at epoch', init_ep)
    else: model.fit(Wtr_f, ytr_w, epochs=a.epochs, initial_epoch=init_ep, batch_size=256, validation_data=(Wva_f, yva_w), class_weight=cw, callbacks=[ck, rl, es, rs], verbose=2)
    hist_all = rs.hist; cum = rs.cum; best_epoch = int(min(hist_all, key=lambda h: h['val_loss'])['epoch'])
    json.dump({'history': hist_all, 'cum_train_s': cum, 'resumes': resumes, 'best_epoch': best_epoch, 'epochs_total': len(hist_all)}, open(DONE, 'w'))
T['stage1_train_s_cumulative'] = cum; model.load_weights(best)
vl = [h['val_loss'] for h in hist_all]; T['stage1_epochs_total'] = len(vl)
best_val_loss = float(model.evaluate(Wva_f, yva_w, batch_size=2048, verbose=0)[0])  # val loss of the restored best weights (valid after a resume too)
def agg_features(Wn, prob):  # per-elimination statistics, equivalent to the authors' groupby(steamid,kill_num,match_id).agg
    n = Wn.shape[0]; P = prob.reshape(n, nsub); Fl = Wn.reshape(n, nsub, -1)
    st = lambda A: np.stack([A.mean(1), A.std(1, ddof=1), A.min(1), A.max(1)], 1)  # same column order as the pandas agg
    return np.concatenate([st(P)] + [st(Fl[:, :, j]) for j in range(Fl.shape[2])], axis=1)
def predict_agg(Wn):
    p = model.predict(Wn.reshape(-1, W, F), batch_size=2048, verbose=0).ravel(); return agg_features(Wn, p), p
Atr, ptr = predict_agg(Wtr); Ava, pva_w = predict_agg(Wva)
if a.verify_agg:
    n = 50; df = pd.DataFrame(Wtr[:n].reshape(n * nsub, -1)); df.columns = df.columns.astype(str); df.insert(0, 'window_prediction', ptr[:n * nsub]); df['g'] = np.repeat(np.arange(n), nsub)
    ref = df.groupby('g').agg(['mean', 'std', 'min', 'max']).to_numpy(); assert np.allclose(ref, Atr[:n], atol=1e-5), 'aggregation mismatch'; log('aggregation matches pandas groupby')
cwa = dict(zip([0, 1], compute_class_weight('balanced', classes=np.array([0, 1]), y=ytr)))
agg = tf.keras.Sequential([Dense(32, activation='relu', input_dim=Atr.shape[1]), Dropout(0.1), Dense(16, activation='relu'), Dropout(0.1), Dense(1, activation='sigmoid')])
agg.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy', F1_Score, tf.keras.metrics.Precision(), tf.keras.metrics.Recall()])
t1 = time.time()
agg.fit(Atr, ytr, epochs=a.agg_epochs, batch_size=256, validation_data=(Ava, yva), class_weight=cwa, callbacks=[EarlyStopping(monitor='val_loss', patience=50, restore_best_weights=True)], verbose=0)
T['elimination_mlp_train_s'] = time.time() - t1; agg.save_weights(os.path.join(a.out, 'elimination_mlp.weights.h5'))
pv = agg.predict(Ava, verbose=0).ravel(); pr, rc, th = precision_recall_curve(yva, pv); f1s = 2 * pr * rc / (pr + rc + 1e-6)
thr = float(th[min(int(np.argmax(f1s)), len(th) - 1)]); log('elimination threshold (validation, authors rule)', thr)
def pm_table(ids, y, prob):
    d = pd.DataFrame({'steamid': ids.steamid, 'match_id': ids.match_id, 'isCheater': y, 'p': prob, 'b': (prob >= thr).astype(int)})
    r = d.groupby(['steamid', 'match_id']).agg(isCheater=('isCheater', 'first'), bt=('b', 'sum'), tot=('b', 'size'), ps=('p', 'sum')).reset_index()
    r['binary_true_avg'] = r.bt / r.tot; r['binary_false_avg'] = (r.tot - r.bt) / r.tot; r['original_prediction_avg'] = r.ps / r.tot; return r
FEATS = ['binary_true_avg', 'binary_false_avg', 'original_prediction_avg']  # all three original RF inputs
Ptr = pm_table(itr, ytr, agg.predict(Atr, verbose=0).ravel()); Pva = pm_table(iva, yva, pv)
rf = RandomForestClassifier(criterion='gini', min_samples_split=10, min_samples_leaf=100, max_features='sqrt', n_estimators=100,
                            class_weight=dict(zip([0, 1], compute_class_weight('balanced', classes=np.array([0, 1]), y=Ptr.isCheater))), random_state=a.seed)
rf.fit(Ptr[FEATS], Ptr.isCheater); joblib.dump(rf, os.path.join(a.out, 'random_forest.joblib'))
# player-match threshold: maximise cheating-class F1 on validation only (candidates = distinct validation scores)
pva_rf = rf.predict_proba(Pva[FEATS])[:, 1]; prm, rcm, thm = precision_recall_curve(Pva.isCheater, pva_rf); f1m = 2 * prm * rcm / (prm + rcm + 1e-12)
pm_thr = float(thm[min(int(np.argmax(f1m[:-1])), len(thm) - 1)]) if len(thm) else 0.5
def metrics(P, thr_=None):
    s = rf.predict_proba(P[FEATS])[:, 1]; p = (s >= (0.5 if thr_ is None else thr_)).astype(int); y = P.isCheater.to_numpy()
    return {'cheating_precision': float(precision_score(y, p, zero_division=0)), 'cheating_recall': float(recall_score(y, p, zero_division=0)), 'cheating_f1': float(f1_score(y, p, zero_division=0)),
            'accuracy': float(accuracy_score(y, p)), 'weighted_f1': float(f1_score(y, p, average='weighted', zero_division=0)), 'confusion_tn_fp_fn_tp': [int(v) for v in confusion_matrix(y, p, labels=[0, 1]).ravel()],
            'n': len(P), 'n_cheating': int(y.sum()), 'predicted_cheating': int(p.sum()), 'average_precision': float(average_precision_score(y, s)) if y.sum() else None, 'n_distinct_scores': int(len(np.unique(s)))}
res = {'model': a.model, 'inputs': a.inputs, 'seed': a.seed, 'dilations': list(DIL) if a.model == 'tcn' else None, 'n_params_stage1': n_params, 'subwindows_per_elim': nsub, 'n_features': F,
       'best_stage1_val_loss': best_val_loss, 'stage1_epochs_total': len(vl), 'stage1_best_epoch': best_epoch, 'stage1_val_loss_history': vl, 'resumes_at_epoch': resumes, 'patience': a.patience, 'deterministic': a.deterministic, 'elim_threshold': thr, 'pm_threshold_val': pm_thr, 'agg_input_dim': int(Atr.shape[1]),
       'n_player_match': {'train': len(Ptr), 'val': len(Pva)}, 'timing_s': T,
       'train_default': metrics(Ptr), 'val_default_0.5': metrics(Pva), 'val_tuned_threshold': metrics(Pva, pm_thr)}
if Xte is not None:
    Pte = pm_table(ite, yte, agg.predict(predict_agg(windows(Xte))[0], verbose=0).ravel()); res['pilot_holdout_default_0.5'] = metrics(Pte); res['pilot_holdout_tuned_threshold'] = metrics(Pte, pm_thr)
Pva.assign(rf_score=pva_rf).to_csv(os.path.join(a.out, 'player_match_val_scores.csv'), index=False)
json.dump({'elim_threshold': thr, 'pm_threshold_val': pm_thr, 'seed': a.seed, 'dilations': list(DIL), 'features_rf': FEATS, 'n_features': F, 'subwindows_per_elim': nsub}, open(os.path.join(a.out, 'frozen_params.json'), 'w'), indent=1)
res['timing_s']['total_s'] = time.time() - t0
json.dump(res, open(os.path.join(a.out, 'result.json'), 'w'), indent=1); log(json.dumps(res, indent=1))
