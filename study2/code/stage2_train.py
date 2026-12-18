"""Study 2 full training (protocol v1): Logistic Regression, XGBoost, DistilBERT for ONE seed. Train and validation partitions only.
usage: python stage2_train.py --inputs <w96_full dir> --out_root <dir> --seed 17 --models lr,xgb,bert [--smoke]"""
import os, sys, json, time, argparse
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')  # needed for deterministic CUDA matmuls
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage2_lib import *
ap = argparse.ArgumentParser(); ap.add_argument('--inputs', required=True); ap.add_argument('--out_root', required=True); ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--models', default='lr,xgb,bert'); ap.add_argument('--smoke', action='store_true', help='SMOKE TEST ONLY: PM subsample, 1 epoch, 20 steps; results are not used'); a = ap.parse_args()
SEED = a.seed; t_start = time.time(); OUT = os.path.join(a.out_root, 'seed%d' % SEED); os.makedirs(OUT, exist_ok=True)
Xtr, ytr, itr = load(a.inputs, 'train'); Xva, yva, iva = load(a.inputs, 'val'); pmk = lambda i: i.steamid + '|' + i.match_id
if a.smoke:
    def subpm(ids, y, X, frac, seed):
        k = pmk(ids); g = pd.DataFrame({'k': k, 'y': y}).groupby('k').y.first(); r = np.random.RandomState(seed); keep = []
        for c in (0, 1): u = g.index[g == c].to_numpy(); keep += list(r.choice(u, max(2, int(round(frac * len(u)))), replace=False))
        m = k.isin(set(keep)).to_numpy(); return ids[m].reset_index(drop=True), y[m], X[m]
    itr, ytr, Xtr = subpm(itr, ytr, Xtr, 0.08, 1); iva, yva, Xva = subpm(iva, yva, Xva, 0.2, 2)
# ---- every preprocessing statistic comes from the TRAINING partition only ----
fire_thr = fire_threshold(Xtr)                                  # training windows only
Str, Sva = summarize(Xtr, fire_thr), summarize(Xva, fire_thr); Ctr, Cva = canonical(Str), canonical(Sva)  # no statistic is estimated here
Ttr, Tva = [to_text(r) for r in Ctr], [to_text(r) for r in Cva]
fp = {'numeric_train': hashlib.sha256(np.ascontiguousarray(Ctr).tobytes()).hexdigest()[:16], 'numeric_val': hashlib.sha256(np.ascontiguousarray(Cva).tobytes()).hexdigest()[:16],
      'text_all': hashlib.sha256('\n'.join(Ttr + Tva).encode()).hexdigest()[:16], 'n_train': len(ytr), 'n_val': len(yva), 'fire_threshold': fire_thr, 'protocol_sha': protocol_sha()}
print('data', Xtr.shape, Xva.shape, fp, flush=True)
code_hash = {f: sha256_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), f)) for f in ('stage2_lib.py', 'stage2_train.py')}


def finalize(name, ptr, pva, hist, extra, files, t0):
    d = os.path.join(OUT, name); thr, rf, pm_thr, Ptr, Pva, s = pm_stage(itr, ytr, ptr, iva, yva, pva, SEED)
    s_tr = rf.predict_proba(Ptr[FEATS])[:, 1]; joblib.dump(rf, os.path.join(d, 'random_forest.joblib'))
    np.save(os.path.join(d, 'elim_scores_train.npy'), ptr.astype(np.float32)); np.save(os.path.join(d, 'elim_scores_val.npy'), pva.astype(np.float32))
    Pva.assign(rf_score=s).to_csv(os.path.join(d, 'player_match_val_scores.csv'), index=False)
    from sklearn.metrics import roc_auc_score
    res = {'model': name, 'seed': SEED, 'protocol_sha': fp['protocol_sha'], 'elim_threshold': thr, 'pm_threshold_val': pm_thr, 'n_player_match': {'train': len(Ptr), 'val': len(Pva)},
           'val_elim_auc': float(roc_auc_score(yva, pva)), 'val_elim_ap': float(average_precision_score(yva, pva)), 'train_elim_auc': float(roc_auc_score(ytr, ptr)),
           'train_default': pm_metrics(Ptr.isCheater, s_tr, 0.5), 'val_default_0.5': pm_metrics(Pva.isCheater, s, 0.5), 'val_tuned_threshold': pm_metrics(Pva.isCheater, s, pm_thr),
           'history': hist, 'timing_s': {'total_s': time.time() - t0}, **extra, 'smoke': a.smoke}
    json.dump(res, open(os.path.join(d, 'result.json'), 'w'), indent=1)
    json.dump({'elim_threshold': thr, 'pm_threshold_val': pm_thr, 'seed': SEED, 'features_rf': FEATS, 'protocol_sha': fp['protocol_sha'], 'fingerprints': fp, 'code_sha256_16': code_hash,
               'train_only_statistics': extra.get('train_only_statistics')}, open(os.path.join(d, 'frozen_params.json'), 'w'), indent=1)
    done = {'files': {f: sha256_file(os.path.join(d, f)) for f in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, f)) and f != 'stage2_done.json'}, 'time': time.strftime('%Y-%m-%d %H:%M:%S')}
    for f in files:
        p = os.path.join(d, f)
        if os.path.isfile(p): done['files'][f] = sha256_file(p)
    json.dump(done, open(os.path.join(d, 'stage2_done.json'), 'w'), indent=1)
    print(name, 'seed', SEED, 'val PM F1 %.4f recall %.4f fpr %.4f thr(el) %.4f thr(pm) %.4f' % (res['val_tuned_threshold']['f1'], res['val_tuned_threshold']['recall'], res['val_tuned_threshold']['fpr'], thr, pm_thr), flush=True)


for name in a.models.split(','):
    d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, 'stage2_done.json')): print('skip (already done)', name, SEED); continue
    t0 = time.time()
    if name == 'lr':
        f, (sc, m) = fit_lr(Ctr, ytr, SEED); joblib.dump({'scaler': sc, 'model': m}, os.path.join(d, 'lr.joblib')); ptr, pva = f(Ctr), f(Cva)
        hist = {'n_iter': [int(x) for x in m.n_iter_], 'max_iter': int(m.max_iter), 'converged': bool(int(m.n_iter_[0]) < m.max_iter)}
        tos = {'scaler_mean_sha': hashlib.sha256(sc.mean_.tobytes()).hexdigest()[:16], 'class_weight': 'balanced (train windows)', 'n_train_windows': len(ytr)}
        finalize('lr', ptr, pva, hist, {'train_only_statistics': tos}, ['lr.joblib'], t0)
    elif name == 'xgb':
        f, m = fit_xgb(Ctr, ytr, Cva, yva, SEED, n_jobs=2); m.save_model(os.path.join(d, 'xgb.json')); ptr, pva = f(Ctr), f(Cva)
        ev = m.evals_result()['validation_0']['logloss']; hist = {'best_iteration': int(m.best_iteration), 'n_rounds_run': len(ev), 'val_logloss': [float(x) for x in ev]}
        tos = {'scale_pos_weight': float((ytr == 0).sum() / (ytr == 1).sum()), 'source': 'train windows'}
        finalize('xgb', ptr, pva, hist, {'train_only_statistics': tos}, ['xgb.json'], t0)
    elif name == 'bert':
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'; assert dev == 'cuda' or a.smoke, 'DistilBERT full training needs the GPU'
        torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        tok = AutoTokenizer.from_pretrained('distilbert-base-uncased'); tok.save_pretrained(os.path.join(d, 'tokenizer'))
        L = np.array([len(x) for x in tok(Ttr + Tva, truncation=False)['input_ids']]); assert L.max() <= 256, 'a text exceeds 256 tokens'; print('tokens all texts: max', L.max(), 'mean', L.mean(), flush=True)
        torch.manual_seed(SEED); model = AutoModelForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2).to(dev)
        cwv = compute_class_weight('balanced', classes=np.array([0, 1]), y=ytr); cw = torch.tensor(cwv, dtype=torch.float32, device=dev)  # train windows only
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01); lossf = torch.nn.CrossEntropyLoss(weight=cw)
        RES = os.path.join(d, 'resume'); os.makedirs(RES, exist_ok=True); last = os.path.join(RES, 'last.pt'); best_p = os.path.join(d, 'bert_best.pt')
        hist, start, best_f1, best_ep = [], 0, -1.0, 0
        if os.path.exists(last):
            st = torch.load(last, map_location=dev); model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); hist, start, best_f1, best_ep = st['hist'], st['epoch'], st['best_f1'], st['best_ep']; print('resumed after epoch', start, flush=True)
        EPOCHS = 1 if a.smoke else 4; ytr_t = np.asarray(ytr, dtype=np.int64)
        for ep in range(start, EPOCHS):
            te = time.time(); model.train(); gen = torch.Generator().manual_seed(SEED * 1000 + ep); torch.manual_seed(SEED * 1000 + ep)  # per-epoch seeds make a resumed run identical
            perm = torch.randperm(len(Ttr), generator=gen).numpy(); tot, nb = 0.0, 0
            for i in range(0, len(perm), 16):
                idx = perm[i:i + 16]; enc = tok([Ttr[k] for k in idx], truncation=True, max_length=256, padding=True, return_tensors='pt').to(dev)
                loss = lossf(model(**enc).logits, torch.tensor(ytr_t[idx], device=dev)); opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss); nb += 1
                if a.smoke and nb >= 20: break
            sv = predict_scores_bert(model, tok, Tva, dev); pr, rc, _ = precision_recall_curve(yva, sv); f1 = float((2 * pr * rc / (pr + rc + 1e-6)).max())
            hist.append({'epoch': ep + 1, 'train_loss_mean': tot / nb, 'val_elim_f1_max_over_thr': f1, 'seconds': time.time() - te})
            if f1 > best_f1: best_f1, best_ep = f1, ep + 1; atomic_write(best_p, lambda p: torch.save(model.state_dict(), p))
            atomic_write(last, lambda p: torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'hist': hist, 'epoch': ep + 1, 'best_f1': best_f1, 'best_ep': best_ep}, p))
            print('epoch', ep + 1, hist[-1], flush=True)
        model.load_state_dict(torch.load(best_p, map_location=dev)); model.to(dev)
        ptr, pva = predict_scores_bert(model, tok, Ttr, dev), predict_scores_bert(model, tok, Tva, dev)
        tos = {'class_weights_train_windows': [float(x) for x in cwv], 'source': 'train windows'}
        extra = {'best_epoch': best_ep, 'best_val_elim_f1': best_f1, 'train_only_statistics': tos, 'device': dev, 'gpu': torch.cuda.get_device_name(0) if dev == 'cuda' else None, 'torch': torch.__version__,
                 'tokens_all_texts': {'max': int(L.max()), 'mean': float(L.mean()), 'n_over_256': int((L > 256).sum()), 'n_texts': len(L)}}
        finalize('bert', ptr, pva, hist, extra, ['bert_best.pt'], t0)
print('done seed', SEED, 'seconds', round(time.time() - t_start), flush=True)
