"""Study 2 frozen evaluator (protocol v1). INFERENCE ONLY: loads frozen models, thresholds and Random Forests; never fits, never tunes a threshold, never estimates a preprocessing statistic.
usage: python stage2_eval.py --inputs <dir> --out_root <study2_train_v1> --part val|test [--allow_test] [--models lr,xgb,bert] [--seeds 17,42,73]
--part test needs --allow_test, refuses if a test result already exists (one-time evaluation), and writes to <run>/test_eval/ (never overwrites)."""
import os, sys, json, time, argparse, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, joblib
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, accuracy_score, average_precision_score, roc_auc_score
from stage2_lib import summarize, canonical, to_text, pm_table, FEATS, sha256_file, protocol_sha, predict_scores_bert
ap = argparse.ArgumentParser(); ap.add_argument('--inputs', required=True); ap.add_argument('--out_root', required=True); ap.add_argument('--part', choices=['val', 'test'], required=True)
ap.add_argument('--allow_test', action='store_true'); ap.add_argument('--models', default='lr,xgb,bert'); ap.add_argument('--seeds', default='17,42,73'); ap.add_argument('--tag', default=''); a = ap.parse_args()
if a.part == 'test': assert a.allow_test, 'the test partition needs --allow_test'
sub = 'val_repro' if a.part == 'val' else 'test_eval'
if a.part == 'test':
    for s in a.seeds.split(','):
        for m in a.models.split(','):
            assert not os.path.exists(os.path.join(a.out_root, 'seed%s' % s, m, sub)), 'a test evaluation already exists for seed %s %s: it is one-time' % (s, m)
Xp = np.load(os.path.join(a.inputs, a.part + '_X.npy')); yp = np.load(os.path.join(a.inputs, a.part + '_y.npy')).astype(int); ids = pd.read_csv(os.path.join(a.inputs, a.part + '_ids.csv'), dtype={'steamid': str, 'match_id': str}); assert len(Xp) == len(yp) == len(ids)
dev = 'cpu'
if 'bert' in a.models.split(','):
    import torch; from transformers import AutoTokenizer, AutoModelForSequenceClassification; dev = 'cuda' if torch.cuda.is_available() else 'cpu'
def metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp), 'f1_cheat': float(f1_score(y, pred, pos_label=1, zero_division=0)), 'precision': float(precision_score(y, pred, zero_division=0)), 'recall': float(recall_score(y, pred, zero_division=0)),
            'fpr': float(fp / max(fp + tn, 1)), 'accuracy': float(accuracy_score(y, pred)), 'f1_weighted': float(f1_score(y, pred, average='weighted', zero_division=0)), 'ap': float(average_precision_score(y, score)), 'auc': float(roc_auc_score(y, score)), 'n_pm': int(len(y)), 'n_cheat_pm': int(y.sum())}
allres = {}
for s in [int(x) for x in a.seeds.split(',')]:
    for m in a.models.split(','):
        d = os.path.join(a.out_root, 'seed%d' % s, m); fz = json.load(open(os.path.join(d, 'frozen_params.json'))); thr, pm_thr, ft = fz['elim_threshold'], fz['pm_threshold_val'], fz['fingerprints']['fire_threshold']
        assert fz['protocol_sha'] == protocol_sha(), 'protocol changed'
        frozen_hash = {f: sha256_file(os.path.join(d, f)) for f in ('frozen_params.json', 'random_forest.joblib')}
        C = canonical(summarize(Xp, ft))
        if m == 'lr': o = joblib.load(os.path.join(d, 'lr.joblib')); p = o['model'].predict_proba(o['scaler'].transform(C))[:, 1]
        elif m == 'xgb':
            import xgboost as xgb; xm = xgb.XGBClassifier(); xm.load_model(os.path.join(d, 'xgb.json')); p = xm.predict_proba(C)[:, 1]
        else:
            tok = AutoTokenizer.from_pretrained(os.path.join(d, 'tokenizer')); bm = AutoModelForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2); bm.load_state_dict(torch.load(os.path.join(d, 'bert_best.pt'), map_location=dev)); bm.to(dev).eval()
            p = predict_scores_bert(bm, tok, [to_text(r) for r in C], dev)
        rf = joblib.load(os.path.join(d, 'random_forest.joblib')); P = pm_table(ids, yp, p, thr); sc = rf.predict_proba(P[FEATS])[:, 1]; pred = (sc >= pm_thr).astype(int); y = P.isCheater.to_numpy().astype(int)
        r = {'model': m, 'seed': s, 'part': a.part, 'elim_threshold_frozen': thr, 'pm_threshold_frozen': pm_thr, 'pm_metrics': metrics(y, pred, sc), 'elim_auc': float(roc_auc_score(yp, p)), 'elim_ap': float(average_precision_score(yp, p)), 'n_windows': int(len(yp)), 'device': dev}
        if a.part == 'val':  # reproduce saved validation predictions
            es = np.load(os.path.join(d, 'elim_scores_val.npy')); S = pd.read_csv(os.path.join(d, 'player_match_val_scores.csv'), dtype={'steamid': str, 'match_id': str}).set_index(['steamid', 'match_id']).rf_score
            ref = S.reindex(pd.MultiIndex.from_frame(P[['steamid', 'match_id']])).to_numpy()
            r['repro'] = {'max_abs_elim_score_diff': float(np.abs(es - p).max()), 'max_abs_pm_score_diff': float(np.abs(ref - sc).max()), 'n_pm_decision_mismatch': int(((ref >= pm_thr) != (sc >= pm_thr)).sum()), 'n_elim_decision_mismatch': int(((es >= thr) != (p >= thr)).sum())}
        assert frozen_hash == {f: sha256_file(os.path.join(d, f)) for f in frozen_hash}, 'frozen file changed during evaluation'
        od = os.path.join(d, sub + a.tag); os.makedirs(od, exist_ok=False)
        np.save(os.path.join(od, 'elim_scores_%s.npy' % a.part), p.astype(np.float32)); P.assign(rf_score=sc, pred=pred).to_csv(os.path.join(od, 'pm_predictions_%s.csv' % a.part), index=False); json.dump(r, open(os.path.join(od, 'metrics_%s.json' % a.part), 'w'), indent=1)
        allres['%s_%d' % (m, s)] = r; print(m, s, a.part, 'F1 %.4f rec %.4f fpr %.4f' % (r['pm_metrics']['f1_cheat'], r['pm_metrics']['recall'], r['pm_metrics']['fpr']), r.get('repro', ''), flush=True)
json.dump({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'part': a.part, 'code_sha256_16': sha256_file(os.path.abspath(__file__)), 'results': allres}, open(os.path.join(a.out_root, 'eval_%s_summary%s.json' % (a.part, a.tag)), 'x'), indent=1)
