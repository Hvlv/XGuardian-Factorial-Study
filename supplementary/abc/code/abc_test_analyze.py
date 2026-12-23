# ABC test analysis (frozen before test set C is read). Reads saved test predictions only; no model is run, nothing is tuned.
import os, json, sys
import numpy as np, pandas as pd
R = '/content/drive/MyDrive/XGuardian_runs'; O = R + '/abc_runs'; E = O + '/eval'; A = E + '/analysis'
SEEDS = [17, 42, 73]; CFG = {'GRU96full': ('gru', 96, 'full'), 'TCN96full': ('tcn', 96, 'full'), 'TCN48full': ('tcn', 48, 'full'), 'TCN48reduced': ('tcn', 48, 'reduced')}
RULES = {'study1': 'pred_study1', 'authors': 'pred_authors'}
CONTRASTS = [('architecture (TCN96full - GRU96full)', 'TCN96full', 'GRU96full'), ('window (TCN48full - TCN96full)', 'TCN48full', 'TCN96full'), ('features (TCN48reduced - TCN48full)', 'TCN48reduced', 'TCN48full')]
B = 2000; SEED_BOOT = 20261214
def prf(tp, fp, fn, tn):
    p = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0); r = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    f = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0); return p, r, f
def main():
    os.makedirs(A, exist_ok=True); preds = {}; mets = []
    for c, (m, t, f) in CFG.items():
        for s in SEEDS:
            n = 'seed%d_%s_w%d_%s' % (s, m, t, f); d = pd.read_csv('%s/test/%s/pm_predictions.csv' % (E, n), dtype={'steamid': str, 'match_id': str}); tm = json.load(open('%s/test/%s/test_metrics.json' % (E, n)))
            preds[(c, s)] = d
            for r in RULES:
                x = tm[r + '_rule']; row = {'config': c, 'seed': s, 'rule': r, 'n_player_match': tm['n_test_player_match']}; row.update({k: v for k, v in x.items() if k != 'tn_fp_fn_tp'})
                row.update(dict(zip(['TN', 'FP', 'FN', 'TP'], x['tn_fp_fn_tp']))); mets.append(row)
    M = pd.DataFrame(mets); M.to_csv(A + '/per_run_test_metrics.csv', index=False)
    num = [c for c in M.columns if c not in ('config', 'seed', 'rule')]
    g = M.groupby(['rule', 'config'], sort=False)[num]; S = pd.concat([g.mean().add_suffix('_mean'), g.std(ddof=1).add_suffix('_sd')], axis=1).reset_index(); S.to_csv(A + '/seed_mean_sd.csv', index=False)
    # paired player-cluster bootstrap: resample players (steamid); every run/rule uses the same resamples
    players = sorted(set().union(*[set(d.steamid) for d in preds.values()])); idx = {p: i for i, p in enumerate(players)}; Np = len(players); keys = []; stats = {}
    for (c, s), d in preds.items():
        for r, col in RULES.items():
            y = d.isCheater.to_numpy(); p = d[col].to_numpy(); S4 = np.zeros((Np, 4)); pi = d.steamid.map(idx).to_numpy()
            for k, v in enumerate([(y == 1) & (p == 1), (y == 0) & (p == 1), (y == 1) & (p == 0), (y == 0) & (p == 0)]): np.add.at(S4[:, k], pi, v.astype(float))
            stats[(c, s, r)] = S4
    rng = np.random.RandomState(SEED_BOOT); cnt = rng.multinomial(Np, np.full(Np, 1.0 / Np), size=B).astype(float)
    def totals(c, s, r): T = stats[(c, s, r)]; return [cnt @ T[:, k] for k in range(4)], [T[:, k].sum() for k in range(4)]
    def seedmean(c, r, which):
        out_b = []; out_p = []
        for s in SEEDS:
            (tp, fp, fn, tn), (tp0, fp0, fn0, tn0) = totals(c, s, r); pb, rb, fb = prf(tp, fp, fn, tn); p0, r0, f0 = prf(np.array(tp0), np.array(fp0), np.array(fn0), np.array(tn0)); out_b.append((pb, rb, fb)); out_p.append((p0, r0, f0))
        return np.mean(out_b, 0), np.mean(out_p, 0)
    rows = []; crow = []
    for r in RULES:
        sm = {c: seedmean(c, r, None) for c in CFG}
        for c in CFG:
            b, p0 = sm[c]
            for k, nm in enumerate(['precision', 'recall', 'f1']): rows.append({'rule': r, 'config': c, 'metric': 'cheating_' + nm, 'seed_mean': float(p0[k]), 'ci_low': float(np.percentile(b[k], 2.5)), 'ci_high': float(np.percentile(b[k], 97.5))})
        for lab, a, bb in CONTRASTS:
            for k, nm in enumerate(['precision', 'recall', 'f1']):
                db = sm[a][0][k] - sm[bb][0][k]; d0 = float(sm[a][1][k] - sm[bb][1][k]); lo, hi = np.percentile(db, [2.5, 97.5])
                crow.append({'rule': r, 'contrast': lab, 'metric': 'cheating_' + nm, 'difference_seed_mean': d0, 'ci_low': float(lo), 'ci_high': float(hi), 'ci_excludes_zero': bool(lo > 0 or hi < 0), 'bootstrap_share_positive': float((db > 0).mean())})
    pd.DataFrame(rows).to_csv(A + '/bootstrap_config_seed_mean.csv', index=False); pd.DataFrame(crow).to_csv(A + '/bootstrap_contrasts.csv', index=False)
    rr = []
    for (c, s, r), T in stats.items():
        (tp, fp, fn, tn), _ = totals(c, s, r); _, _, fb = prf(tp, fp, fn, tn); rr.append({'rule': r, 'config': c, 'seed': s, 'f1_ci_low': float(np.percentile(fb, 2.5)), 'f1_ci_high': float(np.percentile(fb, 97.5))})
    pd.DataFrame(rr).to_csv(A + '/bootstrap_per_run_f1.csv', index=False)
    json.dump({'n_players': Np, 'B': B, 'seed': SEED_BOOT, 'player_matches_per_config': {c: int(len(preds[(c, 17)])) for c in CFG}}, open(A + '/analysis_meta.json', 'w'), indent=1)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(S[['rule', 'config', 'cheating_f1_mean', 'cheating_f1_sd', 'cheating_precision_mean', 'cheating_recall_mean', 'fpr_mean', 'accuracy_mean', 'weighted_f1_mean']].round(4).to_string()); print(pd.DataFrame(crow).round(4).to_string())
if __name__ == '__main__': main()
