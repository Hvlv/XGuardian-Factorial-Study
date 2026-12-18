"""Paired player-cluster bootstrap on the frozen TEST predictions (protocol v1). Players are resampled with replacement; all player-matches of a selected player are kept; every model/seed metric is recomputed on the same resample.
usage: python stage2_bootstrap.py --out_root <study2_train_v1> [--B 10000] [--seed 20261209]"""
import os, sys, json, argparse, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--out_root', required=True); ap.add_argument('--B', type=int, default=10000); ap.add_argument('--seed', type=int, default=20261209); ap.add_argument('--part', default='test'); a = ap.parse_args()
M = ['lr', 'xgb', 'bert']; SEEDS = [17, 42, 73]; sub = 'test_eval' if a.part == 'test' else 'val_repro'
D = {}
for m in M:
    for s in SEEDS:
        D[(m, s)] = pd.read_csv(os.path.join(a.out_root, 'seed%d' % s, m, sub, 'pm_predictions_%s.csv' % a.part), dtype={'steamid': str, 'match_id': str}).sort_values(['steamid', 'match_id']).reset_index(drop=True)
ref = D[('lr', 17)]
for k, v in D.items(): assert (v.steamid.values == ref.steamid.values).all() and (v.match_id.values == ref.match_id.values).all() and (v.isCheater.values == ref.isCheater.values).all(), 'player-match order differs: ' + str(k)
y = ref.isCheater.to_numpy().astype(float); players, pidx = np.unique(ref.steamid.to_numpy(), return_inverse=True); P = len(players); N = len(y)
rng = np.random.RandomState(a.seed); W = np.zeros((a.B, N), dtype=np.float32)
for b0 in range(0, a.B, 500):
    cnt = rng.multinomial(P, np.full(P, 1.0 / P), size=min(500, a.B - b0)).astype(np.float32); W[b0:b0 + cnt.shape[0]] = cnt[:, pidx]  # PM weight = number of times its player was drawn
def stats(w, pred):  # weighted confusion -> f1, recall, fpr, precision (vectorised over rows of w)
    tp = w @ (y * pred); fn = w @ (y * (1 - pred)); fp = w @ ((1 - y) * pred); tn = w @ ((1 - y) * (1 - pred))
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9); return {'f1': f1, 'recall': tp / np.maximum(tp + fn, 1e-9), 'fpr': fp / np.maximum(fp + tn, 1e-9), 'precision': tp / np.maximum(tp + fp, 1e-9)}
full = np.ones((1, N), dtype=np.float32); PT = {}; BS = {}
for k, v in D.items(): pred = v.pred.to_numpy().astype(float); PT[k] = {n: float(x[0]) for n, x in stats(full, pred).items()}; BS[k] = stats(W, pred)
def mean_over_seeds(m, met, src): return np.mean([src[(m, s)][met] if src is BS else src[(m, s)][met] for s in SEEDS], axis=0)
out = {'B': a.B, 'seed': a.seed, 'n_players': int(P), 'n_player_matches': int(N), 'n_cheat_pm': int(y.sum()), 'models': {}, 'paired_differences': {}, 'per_seed_paired_differences': {}}
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
for m in M:
    out['models'][m] = {}
    for met in ('f1', 'recall', 'fpr', 'precision'):
        pt = np.mean([PT[(m, s)][met] for s in SEEDS]); bs = mean_over_seeds(m, met, BS)
        out['models'][m][met] = {'point_mean_over_seeds': float(pt), 'sd_over_seeds': float(np.std([PT[(m, s)][met] for s in SEEDS], ddof=1)), 'ci95': ci(bs), 'per_seed': {str(s): PT[(m, s)][met] for s in SEEDS}}
for (A, B_) in (('bert', 'lr'), ('bert', 'xgb'), ('lr', 'xgb')):
    for met in ('f1', 'recall', 'fpr'):
        d = mean_over_seeds(A, met, BS) - mean_over_seeds(B_, met, BS); pt = out['models'][A][met]['point_mean_over_seeds'] - out['models'][B_][met]['point_mean_over_seeds']
        out['paired_differences']['%s_minus_%s_%s' % (A, B_, met)] = {'point': float(pt), 'ci95': ci(d), 'share_resamples_gt0': float((d > 0).mean())}
    for s in SEEDS:
        d = BS[(A, s)]['f1'] - BS[(B_, s)]['f1']; out['per_seed_paired_differences']['%s_minus_%s_f1_seed%d' % (A, B_, s)] = {'point': PT[(A, s)]['f1'] - PT[(B_, s)]['f1'], 'ci95': ci(d)}
# joint EQ1 event: bert mean F1 exceeds BOTH baselines in the same resample
d1 = mean_over_seeds('bert', 'f1', BS) - mean_over_seeds('lr', 'f1', BS); d2 = mean_over_seeds('bert', 'f1', BS) - mean_over_seeds('xgb', 'f1', BS); out['share_resamples_bert_exceeds_both'] = float(((d1 > 0) & (d2 > 0)).mean())
json.dump(out, open(os.path.join(a.out_root, 'bootstrap_%s_results.json' % a.part), 'x'), indent=1); print(json.dumps({'models': {m: {k: [round(v['point_mean_over_seeds'], 4), [round(c, 4) for c in v['ci95']]] for k, v in out['models'][m].items()} for m in M}, 'diff': {k: [round(v['point'], 4), [round(c, 4) for c in v['ci95']], round(v['share_resamples_gt0'], 3)] for k, v in out['paired_differences'].items() if k.endswith('_f1')}, 'both': out['share_resamples_bert_exceeds_both'], 'n': [P, N, int(y.sum())]}))
