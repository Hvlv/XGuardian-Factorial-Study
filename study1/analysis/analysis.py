"""Study 1 statistical and trade-off analysis. Reads only frozen test predictions (GPU, frozen validation thresholds)
and the verified CPU validation benchmark (protocol v4.1.0). No model, threshold or design is changed."""
import json, itertools, numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from scipy import stats

OUT = '/home/claude/work/out'
import os; os.makedirs(OUT, exist_ok=True)
y = np.load('y.npy'); pid = np.load('pid.npy'); P = pd.read_csv('test_preds.csv'); B = pd.read_csv('bench24.csv')
n_pm, n_pl = len(y), len(np.unique(pid))
R = {}
R['n_player_matches'] = int(n_pm); R['n_players'] = int(n_pl); R['n_cheating_pm'] = int(y.sum())
# players with at least one cheating player-match
R['n_cheating_players'] = int(len(np.unique(pid[y == 1])))

# ---------------- per-run table ----------------
B['run'] = ['seed%d__%s_w%d_%s' % (r.seed, r.emb, r.win, r.feat) for r in B.itertuples()]
assert list(P.columns) == sorted(P.columns) and set(P.columns) == set(B.run)
P = P[B.run]  # same order as bench rows
def metrics(p, w=None):
    w = np.ones(len(y)) if w is None else w
    tp = (w * y * p).sum(); fp = (w * (1 - y) * p).sum(); fn = (w * y * (1 - p)).sum(); tn = (w * (1 - y) * (1 - p)).sum()
    prec = tp / (tp + fp) if tp + fp else 0.; rec = tp / (tp + fn); f1 = 2 * tp / (2 * tp + fp + fn)
    f1n = 2 * tn / (2 * tn + fn + fp); n1 = tp + fn; n0 = tn + fp
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1, fpr=fp / (fp + tn), acc=(tp + tn) / (tp + tn + fp + fn),
                wf1=(n1 * f1 + n0 * f1n) / (n1 + n0), npred=tp + fp)
M = pd.DataFrame([metrics(P[r].values) for r in B.run]); D = pd.concat([B, M], axis=1)
D['emb_x'] = np.where(D.emb == 'tcn', .5, -.5); D['feat_x'] = np.where(D.feat == 'reduced', .5, -.5); D['win_x'] = np.where(D.win == 48, .5, -.5)
D['cfg'] = D.emb.str.upper() + ' ' + D.win.astype(str) + ' ' + D.feat
D['model_mb'] = D.w1 + D.w2 + D.rf
D['hi_cal'] = ((D.cb > 80) | (D.ca > 80)).astype(int)
D['low_ratio'] = (D.dr < 0.6).astype(int)
R['n_hi_cal_gt80'] = int(D.hi_cal.sum()); R['n_low_ratio_lt06'] = int(D.low_ratio.sum())
R['hi_cal_counts_by_cfg'] = D.groupby('cfg').hi_cal.sum().to_dict()
D.to_csv(f'{OUT}/per_run_all.csv', index=False)

# ---------------- regression ----------------
def ols_table(col, log=False, data=D, extra=''):
    d = data.copy(); d['yv'] = np.log(d[col]) if log else d[col]
    m = smf.ols('yv ~ emb_x*feat_x*win_x' + extra, d).fit(); ci = m.conf_int()
    names = {'emb_x': 'Embedding (TCN - GRU)', 'feat_x': 'Features (reduced - full)', 'win_x': 'Window (48 - 96)',
             'emb_x:feat_x': 'Embedding x Features', 'emb_x:win_x': 'Embedding x Window', 'feat_x:win_x': 'Features x Window',
             'emb_x:feat_x:win_x': 'Embedding x Features x Window'}
    rows = []
    for k, nm in names.items():
        rows.append(dict(term=nm, est=m.params[k], se=m.bse[k], lo=ci.loc[k, 0], hi=ci.loc[k, 1], t=m.tvalues[k], p=m.pvalues[k]))
    t = pd.DataFrame(rows)
    # partial eta squared from sums of squares (balanced: all terms orthogonal)
    ss_res = m.ssr; ssy = ((d.yv - d.yv.mean()) ** 2).sum()
    t['ss'] = [m.params[k] ** 2 * (d[[c for c in ['emb_x', 'feat_x', 'win_x'] if c in k.split(':')]].prod(axis=1) ** 2).sum() for k in names]
    t['eta2_partial'] = t.ss / (t.ss + ss_res); t['eta2'] = t.ss / ssy
    info = dict(r2=m.rsquared, resid_sd=float(np.sqrt(m.scale)), df_resid=int(m.df_resid), intercept=m.params['Intercept'],
                shapiro_p=float(stats.shapiro(m.resid).pvalue), model=m)
    return t, info
reg = {}
reg['f1'], i_f1 = ols_table('f1')
reg['lat_med_log'], i_lat = ols_table('le_med', log=True)
reg['lat_med_raw'], _ = ols_table('le_med')
reg['pm_lat_mean_log'], i_pm = ols_table('lp_mean', log=True)
reg['thr_pm_log'], i_thr = ols_table('tp_pm', log=True)
reg['peak_mem_delta'], i_mem = ols_table('dp')
for k, t in reg.items(): t.to_csv(f'{OUT}/reg_{k}.csv', index=False)
R['reg_info'] = {k: {kk: vv for kk, vv in v.items() if kk != 'model'} for k, v in dict(f1=i_f1, lat=i_lat, pm=i_pm, thr=i_thr, mem=i_mem).items()}
# secondary descriptive: other detection metrics (same model)
for c in ['precision', 'recall', 'fpr', 'wf1']:
    reg['det_' + c], _ = ols_table(c); reg['det_' + c].to_csv(f'{OUT}/reg_det_{c}.csv', index=False)
# check: regression coefficient equals contrast of cell means (verification)
cm = D.groupby(['emb', 'feat', 'win']).f1.mean()
def cell(e, f, w): return cm[(e, f, w)]
main_feat = np.mean([cell(e, 'reduced', w) - cell(e, 'full', w) for e in ['gru', 'tcn'] for w in [96, 48]])
three = np.mean([0]) + ((cell('tcn', 'reduced', 48) - cell('tcn', 'full', 48)) - (cell('gru', 'reduced', 48) - cell('gru', 'full', 48))) \
    - ((cell('tcn', 'reduced', 96) - cell('tcn', 'full', 96)) - (cell('gru', 'reduced', 96) - cell('gru', 'full', 96)))
R['check_reg_vs_contrast'] = dict(main_feat_reg=float(reg['f1'].est[1]), main_feat_contrast=float(main_feat),
                                  three_reg=float(reg['f1'].est[6]), three_contrast=float(three))
assert abs(main_feat - reg['f1'].est[1]) < 1e-12 and abs(three - reg['f1'].est[6]) < 1e-12

# calibration sensitivity (exploratory, not part of primary analysis): add flag for a high calibration reading
t_s, i_s = ols_table('le_med', log=True, extra=' + hi_cal')
mm = i_s['model']
R['cal_sens'] = dict(hi_cal_coef=float(mm.params['hi_cal']), hi_cal_ci=[float(x) for x in mm.conf_int().loc['hi_cal']], hi_cal_p=float(mm.pvalues['hi_cal']),
                     pct_hi_cal=float((np.exp(mm.params['hi_cal']) - 1) * 100))
t_s.to_csv(f'{OUT}/reg_lat_med_log_calsens.csv', index=False)
t_s2, i_s2 = ols_table('f1', extra=' + hi_cal')
R['cal_sens_f1_hi_cal_coef'] = float(i_s2['model'].params['hi_cal']); reg['lat_cal'] = t_s
# a flag-only check: latency difference between flagged and unflagged runs inside each configuration
D['lat_rel_cfg'] = D.le_med / D.groupby('cfg').le_med.transform('mean') - 1
R['lat_rel_flag_mean_pct'] = D.groupby('hi_cal').lat_rel_cfg.mean().mul(100).to_dict()
R['cal_vs_latency_corr'] = dict(
    before=float(stats.spearmanr(D.cb, D.lat_rel_cfg).statistic), after=float(stats.spearmanr(D.ca, D.lat_rel_cfg).statistic))
# drift ratio: only 4 attempts?
R['att2_runs'] = int((D.att == 2).sum()); R['dr_min'] = float(D.dr.min()); R['dr_max'] = float(D.dr.max())

# ---------------- configuration table ----------------
cfgs = [(e, f, w) for e in ['gru', 'tcn'] for f in ['full', 'reduced'] for w in [96, 48]]   # index = e*4+f*2+w'
cfg_names = ['%s %d %s' % (e.upper(), w, f) for e, f, w in cfgs]
runs_of = {c: [D.index[(D.emb == c[0]) & (D.feat == c[1]) & (D.win == c[2])].tolist()] for c in cfgs}
runs_of = {c: sorted(v[0], key=lambda i: D.seed[i]) for c, v in runs_of.items()}
def agg(col, c): v = D.loc[runs_of[c], col].values; return v.mean(), v.std(ddof=1)
rows = []
for c, nm in zip(cfgs, cfg_names):
    r = dict(cfg=nm, emb=c[0].upper(), feat=c[1], win=c[2])
    for col in ['f1', 'precision', 'recall', 'fpr', 'acc', 'wf1', 'le_med', 'le_mean', 'le_p95', 'lp_mean', 'lp_med', 'lp_p95', 'tp_el', 'tp_pm', 'dp', 'dl', 'pk', 'model_mb', 'cv']:
        r[col], r[col + '_sd'] = agg(col, c)
    r['p1'] = int(D.loc[runs_of[c][0], 'p1']); r['p2'] = int(D.loc[runs_of[c][0], 'p2']); r['rfn'] = float(D.loc[runs_of[c], 'rfn'].mean())
    r['f1_seeds'] = D.loc[runs_of[c], 'f1'].tolist(); r['le_seeds'] = D.loc[runs_of[c], 'le_med'].tolist()
    r['n_hi_cal'] = int(D.loc[runs_of[c], 'hi_cal'].sum())
    rows.append(r)
C = pd.DataFrame(rows); C.to_csv(f'{OUT}/config_table.csv', index=False)

# ---------------- player-cluster bootstrap ----------------
NB = 10000
def run_boot(seed):
    rng = np.random.default_rng(seed)
    upl = np.unique(pid); inv = np.searchsorted(upl, pid)
    f = np.zeros((NB, 24), np.float32)
    Pm = P.values.astype(np.float32); Y = y.astype(np.float32)
    A_tp = Y[:, None] * Pm; A_fp = (1 - Y)[:, None] * Pm; A_fn = Y[:, None] * (1 - Pm)
    for s in range(0, NB, 1000):
        cnt = rng.multinomial(len(upl), np.ones(len(upl)) / len(upl), size=1000).astype(np.float32)   # players resampled with replacement
        W = cnt[:, inv]                                                                         # all player-matches of each chosen player kept
        tp = W @ A_tp; fp = W @ A_fp; fn = W @ A_fn
        f[s:s + 1000] = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9), 0)
    return f
Fb = run_boot(20261208); Fb2 = run_boot(777)
def cfg_mean(Fm):  # (NB,24)->(NB,8)
    return np.stack([Fm[:, runs_of[c]].mean(axis=1) for c in cfgs], axis=1)
Cb = cfg_mean(Fb); Cb2 = cfg_mean(Fb2)
C0 = np.array([C.f1[i] for i in range(8)])
idx = lambda e, f, w: ['gru', 'tcn'].index(e) * 4 + ['full', 'reduced'].index(f) * 2 + [96, 48].index(w)
def effects(c):   # c: (..., 8) config-mean F1
    g = lambda e, f, w: c[..., idx(e, f, w)]
    E, Fs, Ws = ['gru', 'tcn'], ['full', 'reduced'], [96, 48]
    out = {}
    out['Embedding (TCN - GRU)'] = np.mean([g('tcn', f, w) - g('gru', f, w) for f in Fs for w in Ws], axis=0)
    out['Features (reduced - full)'] = np.mean([g(e, 'reduced', w) - g(e, 'full', w) for e in E for w in Ws], axis=0)
    out['Window (48 - 96)'] = np.mean([g(e, f, 48) - g(e, f, 96) for e in E for f in Fs], axis=0)
    fe = lambda e, w: g(e, 'reduced', w) - g(e, 'full', w)
    out['Embedding x Features'] = np.mean([(fe('tcn', w) - fe('gru', w)) for w in Ws], axis=0)
    we = lambda e, f: g(e, f, 48) - g(e, f, 96)
    out['Embedding x Window'] = np.mean([(we('tcn', f) - we('gru', f)) for f in Fs], axis=0)
    wf = lambda f, e: g(e, f, 48) - g(e, f, 96)
    out['Features x Window'] = np.mean([(wf('reduced', e) - wf('full', e)) for e in E], axis=0)
    out['Embedding x Features x Window'] = (fe('tcn', 48) - fe('gru', 48)) - (fe('tcn', 96) - fe('gru', 96))
    for w in Ws: out['Embedding x Features at %d ticks' % w] = fe('tcn', w) - fe('gru', w)
    return out
def summarize(point, bs, bs2=None):
    lo, hi = np.percentile(bs, [2.5, 97.5])
    d = dict(est=float(point), lo=float(lo), hi=float(hi), se=float(bs.std(ddof=1)), bias=float(bs.mean() - point))
    if bs2 is not None: d['lo2'], d['hi2'] = [float(v) for v in np.percentile(bs2, [2.5, 97.5])]
    return d
E0 = effects(C0); Eb = effects(Cb); Eb2 = effects(Cb2)
boot_eff = pd.DataFrame([dict(term=k, **summarize(E0[k], Eb[k], Eb2[k])) for k in E0]); boot_eff.to_csv(f'{OUT}/boot_effects.csv', index=False)
R['boot_ci_stability_max_abs_diff'] = float(max(np.abs(boot_eff.lo - boot_eff.lo2).max(), np.abs(boot_eff.hi - boot_eff.hi2).max()))
# config-level F1 with bootstrap CI
cfg_ci = pd.DataFrame([dict(cfg=n, **summarize(C0[i], Cb[:, i])) for i, n in enumerate(cfg_names)]); cfg_ci.to_csv(f'{OUT}/boot_cfg_f1.csv', index=False)
# matched pairs (0.02 criterion and the other comparisons)
pairs = []
for e in ['gru', 'tcn']:
    for w in [96, 48]:
        pairs.append(('Features: reduced - full', '%s %d' % (e.upper(), w), idx(e, 'reduced', w), idx(e, 'full', w)))
for e in ['gru', 'tcn']:
    for f in ['full', 'reduced']:
        pairs.append(('Window: 48 - 96', '%s %s' % (e.upper(), f), idx(e, f, 48), idx(e, f, 96)))
for f in ['full', 'reduced']:
    for w in [96, 48]:
        pairs.append(('Embedding: TCN - GRU', '%s %d' % (f, w), idx('tcn', f, w), idx('gru', f, w)))
prow = []
for fam, lab, a, b in pairs:
    pt = C0[a] - C0[b]; bs = Cb[:, a] - Cb[:, b]; s = summarize(pt, bs)
    # seed-level paired differences (same training seed)
    sd = [float(D.f1[runs_of[cfgs[a]][k]] - D.f1[runs_of[cfgs[b]][k]]) for k in range(3)]
    r = dict(family=fam, label=lab, **s, seed_diffs=sd, seed_sd=float(np.std(sd, ddof=1)))
    for thr in [0.01, 0.02, 0.03]:
        r['p_loss_gt_%d' % int(thr * 100)] = float((bs < -thr).mean())
    prow.append(r)
PR = pd.DataFrame(prow)
def verdict(r, thr):
    if r.family == 'Embedding: TCN - GRU': return ''
    if r.hi < -thr: return 'Meaningful loss (CI below -%.2f)' % thr
    if r.est < -thr: return 'Loss above %.2f in point estimate; CI includes smaller loss' % thr
    if r.lo < -thr: return 'No loss above %.2f in point estimate; cannot rule it out' % thr
    return 'No meaningful loss (CI above -%.2f)' % thr
for thr in [0.01, 0.02, 0.03]: PR['verdict_%d' % int(thr * 100)] = [verdict(r, thr) for r in PR.itertuples()]
PR.to_csv(f'{OUT}/boot_pairs.csv', index=False)

# ---------------- latency: per-seed and effect sizes ----------------
lat_pct = reg['lat_med_log'].copy()
for c in ['est', 'lo', 'hi']: lat_pct[c + '_pct'] = (np.exp(lat_pct[c]) - 1) * 100
lat_pct.to_csv(f'{OUT}/lat_effects_pct.csv', index=False)
# matched latency differences by seed (same seed index; one value per run)
lrows = []
for fam, lab, a, b in pairs:
    d = np.array([D.le_med[runs_of[cfgs[a]][k]] / D.le_med[runs_of[cfgs[b]][k]] - 1 for k in range(3)]) * 100
    lrows.append(dict(family=fam, label=lab, mean_pct=d.mean(), sd_pct=d.std(ddof=1), min_pct=d.min(), max_pct=d.max(),
                      diff_ms=C.le_med[a] - C.le_med[b]))
pd.DataFrame(lrows).to_csv(f'{OUT}/lat_pairs.csv', index=False)

# ---------------- Pareto ----------------
def pareto_mask(f, l):   # f maximise, l minimise; returns True when non-dominated. f,l: (...,8)
    nd = np.ones(f.shape, bool)
    for j in range(8):
        dom = (f >= f[..., [j]]) & (l <= l[..., [j]]) & ((f > f[..., [j]]) | (l < l[..., [j]]))
        dom[..., j] = False
        nd[..., j] = ~dom.any(axis=-1)
    return nd
lat0 = C.le_med.values; lat_alt = C.lp_mean.values; thr_alt = C.tp_pm.values
nd0 = pareto_mask(C0, lat0)
R['pareto_nondominated'] = [cfg_names[i] for i in range(8) if nd0[i]]
R['pareto_nondominated_pm_latency'] = [cfg_names[i] for i in range(8) if pareto_mask(C0, lat_alt)[i]]
R['pareto_nondominated_throughput'] = [cfg_names[i] for i in range(8) if pareto_mask(C0, -thr_alt)[i]]
mem0 = C.dp.values; size0 = C.model_mb.values
R['pareto_nondominated_memory'] = [cfg_names[i] for i in range(8) if pareto_mask(C0, mem0)[i]]
R['pareto_nondominated_size'] = [cfg_names[i] for i in range(8) if pareto_mask(C0, size0)[i]]
# membership probability: (a) players only (latency fixed at the 3-seed mean); (b) players and seeds resampled jointly
mem_a = pareto_mask(Cb, np.broadcast_to(lat0, Cb.shape)).mean(axis=0)
rng = np.random.default_rng(99)
F1_runs = Fb  # (NB,24)
lat_runs = D.le_med.values
sel = rng.integers(0, 3, size=(NB, 8, 3))   # seed draws per configuration
Fs = np.zeros((NB, 8)); Ls = np.zeros((NB, 8))
for i, c in enumerate(cfgs):
    ridx = np.array(runs_of[c])[sel[:, i, :]]            # (NB,3) run indices
    Fs[:, i] = np.take_along_axis(F1_runs, ridx, axis=1).mean(axis=1); Ls[:, i] = lat_runs[ridx].mean(axis=1)
mem_b = pareto_mask(Fs, Ls).mean(axis=0)
pareto_tab = pd.DataFrame(dict(cfg=cfg_names, f1=C0, lat=lat0, nondominated=nd0, p_nd_players=mem_a, p_nd_players_seeds=mem_b))
pareto_tab.to_csv(f'{OUT}/pareto.csv', index=False)
# trade-off vs reference GRU 96 full
ref = idx('gru', 'full', 96); trows = []
for i, n in enumerate(cfg_names):
    if i == ref: continue
    bs = Cb[:, i] - Cb[:, ref]; s = summarize(C0[i] - C0[ref], bs)
    trows.append(dict(cfg=n, dF1=s['est'], lo=s['lo'], hi=s['hi'], dlat_ms=lat0[i] - lat0[ref], dlat_pct=(lat0[i] / lat0[ref] - 1) * 100,
                      dthr_pct=(thr_alt[i] / thr_alt[ref] - 1) * 100, dmem_mb=mem0[i] - mem0[ref], dsize_mb=size0[i] - size0[ref],
                      p_loss_gt_02=float((bs < -0.02).mean())))
TR = pd.DataFrame(trows); TR.to_csv(f'{OUT}/tradeoff_vs_ref.csv', index=False)

# ---------------- variability summaries and checks ----------------
R['f1_seed_sd_range'] = [float(C.f1_sd.min()), float(C.f1_sd.max())]
R['lat_seed_sd_range'] = [float(C.le_med_sd.min()), float(C.le_med_sd.max())]
R['lat_cv_pct_range'] = [float((C.le_med_sd / C.le_med).min() * 100), float((C.le_med_sd / C.le_med).max() * 100)]
R['f1_range_all_runs'] = [float(D.f1.min()), float(D.f1.max())]
# bootstrap check: point estimates equal bootstrap-free recomputation
R['check_boot_point_equals_direct'] = bool(np.allclose(C0, [np.mean([metrics(P[D.run[j]].values)['f1'] for j in runs_of[c]]) for c in cfgs]))
R['check_boot_means_close_to_point'] = float(np.abs(Cb.mean(axis=0) - C0).max())
# variance decomposition: share of F1 variance across 24 runs explained by seed (within-cell) versus design factors
ss_tot = ((D.f1 - D.f1.mean()) ** 2).sum(); ss_within = sum(((D.f1[runs_of[c]] - D.f1[runs_of[c]].mean()) ** 2).sum() for c in cfgs)
R['f1_ss_within_cell_share'] = float(ss_within / ss_tot)
# player-matches and players: bootstrap sample sizes
R['boot'] = dict(B=NB, seeds=[20261208, 777], percentile_ci=True)
# decision agreement across seeds (how often seeds differ per player-match inside a configuration)
agree = []
for c in cfgs:
    A = P.iloc[:, runs_of[c]].values; agree.append(float((A.min(axis=1) == A.max(axis=1)).mean()))
R['seed_decision_agreement'] = dict(zip(cfg_names, agree))
# granularity: effect of one player-match decision on F1 at each run's operating point
g = []
for r in D.itertuples():
    tp, fp, fn = r.tp, r.fp, r.fn
    f = lambda tp, fp, fn: 2 * tp / (2 * tp + fp + fn)
    g.append(dict(run=r.run, f1=r.f1, gain_tp=f(tp + 1, fp, fn - 1) - r.f1, lose_tp=f(tp - 1, fp, fn + 1) - r.f1, add_fp=f(tp, fp + 1, fn) - r.f1, rem_fp=f(tp, fp - 1, fn) - r.f1))
G = pd.DataFrame(g); G.to_csv(f'{OUT}/one_decision_effect.csv', index=False)
R['one_decision'] = dict(gain_tp=[float(G.gain_tp.min()), float(G.gain_tp.max())], lose_tp=[float(G.lose_tp.min()), float(G.lose_tp.max())],
                         add_fp=[float(G.add_fp.min()), float(G.add_fp.max())], rem_fp=[float(G.rem_fp.min()), float(G.rem_fp.max())])
# independent check of the latency window effect (log scale)
d96 = np.log(D[D.win == 96].le_med).mean(); d48 = np.log(D[D.win == 48].le_med).mean()
R['check_lat_window_effect'] = dict(reg=float(reg['lat_med_log'].est[2]), direct=float(d48 - d96))
assert abs(d48 - d96 - reg['lat_med_log'].est[2]) < 1e-12
json.dump(R, open(f'{OUT}/results.json', 'w'), indent=1, default=float)
np.save(f'{OUT}/Cb.npy', Cb)
print(json.dumps({k: v for k, v in R.items() if k not in ('reg_info',)}, indent=1, default=float)[:6000])
