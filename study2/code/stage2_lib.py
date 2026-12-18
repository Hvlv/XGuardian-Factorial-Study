"""Study 2 shared library (protocol v1). Used by the sanity script now and by the training script later.
Only the train and validation partitions can be loaded here. The test partition is never read by this file."""
import os, json, time
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (precision_recall_curve, precision_score, recall_score, f1_score, accuracy_score,
                             confusion_matrix, average_precision_score)

PROTOCOL = {  # frozen before any Stage 2 training; mirrors proposal Sections 3.1, 3.2 and 3.4
    'version': 'stage2_protocol_v1',
    'representation': {'features': 'full-8', 'window_ticks': 96, 'source': 'Stage 2 validation-only selection rule (Sec 3.1)'},
    'channels': ['t', 'If', 'Ie', 'vx', 'vy', 'ax', 'ay', 'th'],
    'summary_vars': ['vx', 'vy', 'ax', 'ay', 'th'], 'summary_stats': ['mean', 'std', 'min', 'max', 'range'],
    'extra_fields': ['t_elim', 'window_len', 'fire_count'], 'round_dp': 2,
    'seeds': [17, 42, 73],
    'lr': {'penalty': 'l2', 'C': 1.0, 'class_weight': 'balanced', 'standardize': 'train-set'},
    'xgb': {'defaults': True, 'scale_pos_weight': 'n_neg/n_pos on train windows', 'max_rounds': 500, 'early_stopping': 'validation logloss, patience 50'},
    'bert': {'base': 'distilbert-base-uncased', 'optimizer': 'AdamW', 'lr': 2e-5, 'batch': 16, 'max_len': 256, 'weight_decay': 0.01, 'loss': 'class-weighted CE', 'epochs': 4,
             'checkpoint': 'highest validation elimination-level cheating F1 (max over thresholds)'},
    'threshold': 'maximise cheating-class F1 on validation (elimination level, then player-match level); same code as Study 1',
    'aggregation': 'Study 1 player-match integration: binary_true_avg, binary_false_avg, original_prediction_avg -> Random Forest (Study 1 settings)',
}


def load(inputs, part):
    assert part in ('train', 'val'), 'only train and val partitions may be read'
    d = os.path.join(inputs, '')
    ids = pd.read_csv(d + part + '_ids.csv', dtype={'steamid': str, 'match_id': str})
    return np.load(d + part + '_X.npy'), np.load(d + part + '_y.npy'), ids


def fire_threshold(X_train):
    """Midpoint of the two values of the (z-scored, binary) firing channel, from the training partition only."""
    u = np.unique(X_train[:20000, :, 1]); assert len(u) == 2, 'firing channel is not binary'
    return float((u[0] + u[1]) / 2)


def summarize(X, fire_thr):
    """[n,T,8] z-scored windows -> [n,28] summary vector (unrounded). Order is fixed by feature_names()."""
    X = np.asarray(X); n, T, _ = X.shape; cols = []
    for j in (3, 4, 5, 6, 7):
        A = X[:, :, j].astype(np.float64); mn, mx = A.min(1), A.max(1)
        cols += [A.mean(1), A.std(1, ddof=1), mn, mx, mx - mn]
    ie = X[:, :, 2]; pos = ie.argmax(1)                      # tick where the elimination indicator is on
    cols.append(X[np.arange(n), pos, 0].astype(np.float64))  # t_elim: (z-scored) absolute tick of the elimination
    cols.append(np.full(n, float(T)))                        # window_len
    cols.append((X[:, :, 1] > fire_thr).sum(1).astype(np.float64))  # fire_count: ticks with the firing flag on
    return np.stack(cols, 1)


def feature_names():
    return [f'{v}_{s}' for v in PROTOCOL['summary_vars'] for s in PROTOCOL['summary_stats']] + PROTOCOL['extra_fields']


def canonical(S):
    """The one numeric vector used by ALL three models (rounded to 2 dp, as in the text template)."""
    return np.round(S, PROTOCOL['round_dp'])


def to_text(row, names=None):
    names = names or feature_names()
    return ' ; '.join(f'{n} {v:.2f}' for n, v in zip(names, row))


def parse_text(s, names=None):
    names = names or feature_names(); out = []
    for part, n in zip(s.split(' ; '), names):
        k, v = part.rsplit(' ', 1); assert k == n; out.append(float(v))
    return np.array(out)


# ---------------- elimination-level -> player-match level (copied from the Study 1 pipeline) ----------------
def best_f1_threshold(y, s):
    pr, rc, th = precision_recall_curve(y, s); f1 = 2 * pr * rc / (pr + rc + 1e-6)
    return float(th[min(int(np.argmax(f1)), len(th) - 1)])


def pm_table(ids, y, prob, thr):
    d = pd.DataFrame({'steamid': ids.steamid, 'match_id': ids.match_id, 'isCheater': y, 'p': prob, 'b': (prob >= thr).astype(int)})
    r = d.groupby(['steamid', 'match_id']).agg(isCheater=('isCheater', 'first'), bt=('b', 'sum'), tot=('b', 'size'), ps=('p', 'sum')).reset_index()
    r['binary_true_avg'] = r.bt / r.tot; r['binary_false_avg'] = (r.tot - r.bt) / r.tot; r['original_prediction_avg'] = r.ps / r.tot
    return r


FEATS = ['binary_true_avg', 'binary_false_avg', 'original_prediction_avg']


def pm_stage(ids_tr, y_tr, p_tr, ids_va, y_va, p_va, seed):
    """Elimination scores (train, val) -> elimination threshold (val) -> player-match table -> Random Forest -> PM threshold (val)."""
    thr = best_f1_threshold(y_va, p_va)
    Ptr, Pva = pm_table(ids_tr, y_tr, p_tr, thr), pm_table(ids_va, y_va, p_va, thr)
    rf = RandomForestClassifier(criterion='gini', min_samples_split=10, min_samples_leaf=100, max_features='sqrt', n_estimators=100,
                                class_weight=dict(zip([0, 1], compute_class_weight('balanced', classes=np.array([0, 1]), y=Ptr.isCheater))), random_state=seed)
    rf.fit(Ptr[FEATS], Ptr.isCheater)
    s = rf.predict_proba(Pva[FEATS])[:, 1]
    prm, rcm, thm = precision_recall_curve(Pva.isCheater, s); f1m = 2 * prm * rcm / (prm + rcm + 1e-12)
    pm_thr = float(thm[min(int(np.argmax(f1m[:-1])), len(thm) - 1)]) if len(thm) else 0.5
    return thr, rf, pm_thr, Ptr, Pva, s


def pm_metrics(y, s, thr):
    p = (s >= thr).astype(int); y = np.asarray(y); tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {'f1': float(f1_score(y, p, zero_division=0)), 'precision': float(precision_score(y, p, zero_division=0)), 'recall': float(recall_score(y, p, zero_division=0)),
            'fpr': float(fp / max(fp + tn, 1)), 'accuracy': float(accuracy_score(y, p)), 'ap': float(average_precision_score(y, s)) if y.sum() else None,
            'tn_fp_fn_tp': [int(tn), int(fp), int(fn), int(tp)]}


# ---------------- the two numeric models ----------------
def fit_lr(Ctr, ytr, seed):
    sc = StandardScaler().fit(Ctr)
    m = LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000, random_state=seed).fit(sc.transform(Ctr), ytr)
    return lambda C: m.predict_proba(sc.transform(C))[:, 1], (sc, m)


def fit_xgb(Ctr, ytr, Cva, yva, seed, n_jobs=2):
    import xgboost as xgb
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    m = xgb.XGBClassifier(n_estimators=500, scale_pos_weight=spw, eval_metric='logloss', early_stopping_rounds=50, random_state=seed, n_jobs=n_jobs, tree_method='hist')
    m.fit(Ctr, ytr, eval_set=[(Cva, yva)], verbose=False)
    return (lambda C: m.predict_proba(C)[:, 1]), m


def predict_scores_bert(model, tok, texts, device, bs=128, max_len=256):
    import torch
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, max_length=max_len, padding=True, return_tensors='pt').to(device)
            out.append(torch.softmax(model(**enc).logits, -1)[:, 1].float().cpu().numpy())
    return np.concatenate(out)


def fit_bert(Ttr, ytr, Tva, yva, seed, device, epochs=4, max_len=256, bs=16, log=print, max_steps=None):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.manual_seed(seed); np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained('distilbert-base-uncased')
    model = AutoModelForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2).to(device)
    cw = torch.tensor(compute_class_weight('balanced', classes=np.array([0, 1]), y=ytr), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    lossf = torch.nn.CrossEntropyLoss(weight=cw); g = torch.Generator().manual_seed(seed)
    best = (-1, None, -1); steps = 0
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Ttr), generator=g).numpy()
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            enc = tok([Ttr[k] for k in idx], truncation=True, max_length=max_len, padding=True, return_tensors='pt').to(device)
            loss = lossf(model(**enc).logits, torch.tensor(np.asarray(ytr[idx], dtype=np.int64), device=device))
            opt.zero_grad(); loss.backward(); opt.step(); steps += 1
            if max_steps and steps >= max_steps: break
        sv = predict_scores_bert(model, tok, Tva, device, max_len=max_len)
        pr, rc, _ = precision_recall_curve(yva, sv); f1 = float((2 * pr * rc / (pr + rc + 1e-6)).max())
        log('bert epoch', ep + 1, 'val elim F1(max over thr) %.4f' % f1)
        if f1 > best[0]: best = (f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep + 1)
        if max_steps and steps >= max_steps: break
    model.load_state_dict(best[1]); model.to(device)
    return model, tok, best[0], best[2]


# ---------------- shared helpers for the training and benchmark scripts ----------------
import hashlib, joblib


def sha256_file(p, n=16):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''): h.update(ch)
    return h.hexdigest()[:n]


def atomic_write(path, writer):
    tmp = path + '.tmp'; writer(tmp); os.replace(tmp, path)


def protocol_sha():
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()[:16]
