import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 10, 'axes.titleweight': 'bold', 'figure.dpi': 200, 'savefig.bbox': 'tight'})
O = 'out/'; F = 'figs/'
import os; os.makedirs(F, exist_ok=True)
D = pd.read_csv(O + 'per_run_all.csv'); C = pd.read_csv(O + 'config_table.csv'); CI = pd.read_csv(O + 'boot_cfg_f1.csv')
BE = pd.read_csv(O + 'boot_effects.csv'); PR = pd.read_csv(O + 'boot_pairs.csv'); RG = pd.read_csv(O + 'reg_f1.csv'); LP = pd.read_csv(O + 'lat_effects_pct.csv')
PT = pd.read_csv(O + 'pareto.csv'); R = json.load(open(O + 'results.json'))
BLUE, ORG, GREY, RED = '#2a6fb0', '#d9732b', '#6b6b6b', '#b3261e'
col = lambda e: BLUE if e == 'GRU' else ORG
order = ['GRU 96 full', 'GRU 96 reduced', 'TCN 96 full', 'TCN 96 reduced', 'GRU 48 full', 'GRU 48 reduced', 'TCN 48 full', 'TCN 48 reduced']
C = C.set_index('cfg').loc[order].reset_index(); CI = CI.set_index('cfg').loc[order].reset_index()

# Fig 1: F1 per configuration
fig, ax = plt.subplots(figsize=(7.2, 3.4))
xs = np.arange(8) + np.where(np.arange(8) >= 4, 0.6, 0)
for i, c in enumerate(order):
    e = c.split()[0]; v = D[D.cfg == c].f1.values
    ax.scatter(np.full(3, xs[i]) + np.array([-.12, 0, .12]), v, s=16, color=col(e), alpha=.55, zorder=3)
    ax.errorbar(xs[i], CI.est[i], yerr=[[CI.est[i] - CI.lo[i]], [CI.hi[i] - CI.est[i]]], fmt='D', color=col(e), ms=6, capsize=3, lw=1.3, zorder=4, mfc='white', mew=1.6)
ax.set_xticks(xs); ax.set_xticklabels([o.replace(' ', '\n', 1).replace(' ', '\n') if False else o.replace('GRU ', 'GRU\n').replace('TCN ', 'TCN\n').replace(' ', '\n') for o in order], fontsize=7.5)
ax.set_ylabel('Cheating-class F1 (test)'); ax.set_ylim(0.2, 0.65)
ax.set_title('Test F1 by configuration: three training seeds (dots) and 3-seed mean with player-bootstrap 95% CI')
ax.title.set_fontsize(8.6)
ax.scatter([], [], s=16, color=GREY, alpha=.6, label='One training seed'); ax.errorbar([], [], yerr=[[0], [0]], fmt='D', color=GREY, mfc='white', label='Mean and 95% CI (players only)')
ax.legend(frameon=False, fontsize=7.5, loc='upper left', ncol=2)
fig.savefig(F + 'fig1_f1_by_config.png'); plt.close()

# Fig 2: effects on F1 (regression CI and bootstrap CI)
terms = list(RG.term); fig, ax = plt.subplots(figsize=(7.2, 3.6)); y0 = np.arange(len(terms))[::-1]
bt = BE.set_index('term')
for k, t in enumerate(terms):
    r = RG.iloc[k]; b = bt.loc[t]
    ax.errorbar(r.est, y0[k] + .13, xerr=[[r.est - r.lo], [r.hi - r.est]], fmt='o', color=BLUE, capsize=3, ms=5, lw=1.4)
    ax.errorbar(b.est, y0[k] - .13, xerr=[[b.est - b.lo], [b.hi - b.est]], fmt='s', color=ORG, capsize=3, ms=4.5, lw=1.4)
ax.axvline(0, color='k', lw=.8); [ax.axvline(v, color=GREY, ls='--', lw=.8) for v in (-.02, .02)]
ax.set_yticks(y0); ax.set_yticklabels(terms); ax.set_xlabel('Effect on cheating-class F1 (difference of means)')
ax.errorbar([], [], xerr=[[0], [0]], fmt='o', color=BLUE, label='Factorial regression, 95% CI (24 runs, seed variability)')
ax.errorbar([], [], xerr=[[0], [0]], fmt='s', color=ORG, label='Paired player-cluster bootstrap, 95% CI (players only)')
ax.legend(frameon=False, fontsize=7.2, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=1)
ax.text(.0215, y0[0] + .45, '±0.02', color=GREY, fontsize=7)
fig.savefig(F + 'fig2_effects_f1.png'); plt.close()

# Fig 3: matched pairs and the 0.02 criterion
P2 = PR[PR.family != 'Embedding: TCN - GRU'].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.2, 3.7)); y0 = np.arange(len(P2))[::-1] + np.where(np.arange(len(P2)) >= 4, 0, 0)
y0 = np.array([7, 6, 5, 4, 2.6, 1.6, .6, -.4])
for k, r in P2.iterrows():
    c = BLUE if r.label.startswith('GRU') else ORG
    ax.errorbar(r.est, y0[k], xerr=[[r.est - r.lo], [r.hi - r.est]], fmt='o', color=c, capsize=3, ms=6, lw=1.5, zorder=3)
    sd = eval(r.seed_diffs) if isinstance(r.seed_diffs, str) else r.seed_diffs
    ax.scatter(sd, np.full(3, y0[k]), s=10, color=c, alpha=.35, zorder=2)
for v, ls in ((-.01, ':'), (-.02, '--'), (-.03, ':')): ax.axvline(v, color=RED, ls=ls, lw=1)
ax.axvline(0, color='k', lw=.8)
ax.set_yticks(y0); ax.set_yticklabels([('Features, ' if r.family.startswith('Features') else 'Window, ') + r.label for r in P2.itertuples()])
ax.set_xlabel('Change in cheating-class F1 (reduced minus full; 48 minus 96)')
ax.plot([], [], color=RED, ls='--', label='−0.02 (primary criterion)'); ax.plot([], [], color=RED, ls=':', label='−0.01 and −0.03 (sensitivity)'); ax.legend(frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2)
ax.set_ylim(-1.2, 7.8)
ax.set_title('Pre-specified matched comparisons (mean over seeds, bootstrap 95% CI; small dots are per-seed differences)'); ax.title.set_fontsize(8.2)
fig.savefig(F + 'fig3_meaningful_loss.png'); plt.close()

# Fig 4: latency
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={'width_ratios': [1.25, 1]})
ax = axs[0]
for i, c in enumerate(order):
    e = c.split()[0]; v = D[D.cfg == c].le_med.values
    ax.bar(xs[i], C.le_med[i], color=col(e), alpha=.35, width=.7)
    ax.scatter(np.full(3, xs[i]) + np.array([-.15, 0, .15]), v, s=12, color=col(e), zorder=3)
ax.set_xticks(xs); ax.set_xticklabels([o.replace('GRU ', 'GRU\n').replace('TCN ', 'TCN\n').replace(' ', '\n') for o in order], fontsize=6.5)
ax.set_ylabel('Median latency per elimination (ms)'); ax.set_title('Latency by configuration (dots: 3 seeds)'); ax.title.set_fontsize(8.5)
ax = axs[1]; y0 = np.arange(len(LP))[::-1]
ax.errorbar(LP.est_pct, y0, xerr=[LP.est_pct - LP.lo_pct, LP.hi_pct - LP.est_pct], fmt='o', color=BLUE, capsize=3, ms=5)
ax.axvline(0, color='k', lw=.8); ax.set_yticks(y0); ax.set_yticklabels([t.replace('Embedding', 'Emb.').replace('Features', 'Feat.').replace('Window', 'Win.') for t in LP.term], fontsize=7)
ax.set_xlabel('Effect on latency (%), 95% CI'); ax.set_title('Factorial effects (log scale)'); ax.title.set_fontsize(8.5)
fig.tight_layout(); fig.savefig(F + 'fig4_latency.png'); plt.close()

# Fig 5: Pareto frontier (F1 vs latency)
fig, ax = plt.subplots(figsize=(7.0, 4.4))
nd = PT.nondominated.values
for i, r in C.iterrows():
    e = r.cfg.split()[0]; ci = CI.iloc[i]; dd = D[D.cfg == r.cfg]
    ax.errorbar(r.le_med, ci.est, yerr=[[ci.est - ci.lo], [ci.hi - ci.est]], xerr=[[r.le_med - dd.le_med.min()], [dd.le_med.max() - r.le_med]],
                fmt='o' if 'full' in r.cfg else 's', color=col(e), ms=8 if r.cfg in PT.cfg[PT.nondominated].values else 6, capsize=2, lw=1, alpha=.9,
                mfc=col(e) if 'full' in r.cfg else 'white', mew=1.5, zorder=3)
    dx, dy = {'GRU 96 full': (6, -14), 'GRU 96 reduced': (7, 9), 'TCN 96 full': (6, 12), 'TCN 96 reduced': (6, -14), 'GRU 48 full': (6, -12), 'GRU 48 reduced': (6, -13),
              'TCN 48 full': (6, 7), 'TCN 48 reduced': (6, -12)}[r.cfg]
    ax.annotate(r.cfg, (r.le_med, ci.est), textcoords='offset points', xytext=(dx, dy), fontsize=7, color=col(e), ha='left' if dx > 0 else 'right')
f = PT.set_index('cfg').loc[order]; fr = f[f.nondominated].sort_values('lat')
ax.plot(fr.lat.values, fr.f1.values, color='k', lw=1.1, ls='--', zorder=1)
ax.set_xlabel('Median CPU latency per elimination (ms), lower is better'); ax.set_ylabel('Mean cheating-class F1 (test), higher is better')
ax.set_title('Performance-efficiency trade-off (frontier: non-dominated on the 3-seed means)'); ax.title.set_fontsize(8.8)
ax.errorbar([], [], fmt='o', color=GREY, label='Full features'); ax.errorbar([], [], fmt='s', mfc='white', color=GREY, label='Reduced features')
ax.plot([], [], color=BLUE, lw=3, label='GRU'); ax.plot([], [], color=ORG, lw=3, label='TCN'); ax.plot([], [], 'k--', label='Frontier')
ax.legend(frameon=False, fontsize=7, ncol=1, loc='upper right'); ax.invert_xaxis(); ax.set_ylim(0.27, 0.63)
fig.savefig(F + 'fig5_pareto.png'); plt.close()

# Fig 6: other efficiency axes
fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.9), sharey=True)
for ax, (colx, lab, inv) in zip(axs, [('tp_pm', 'Throughput (player-matches/s)', False), ('dp', 'Peak memory over imports (MB)', True), ('model_mb', 'Model size on disk (MB)', True)]):
    for i, r in C.iterrows():
        e = r.cfg.split()[0]
        ax.scatter(r[colx], CI.est[i], s=30, color=col(e), marker='o' if 'full' in r.cfg else 's', facecolor=col(e) if 'full' in r.cfg else 'white', linewidth=1.4, zorder=3)
        ax.annotate(r.cfg.replace('GRU ', 'G').replace('TCN ', 'T').replace(' full', 'f').replace(' reduced', 'r'), (r[colx], CI.est[i]), textcoords='offset points', xytext=(3, 3), fontsize=6)
    ax.set_xlabel(lab, fontsize=8)
axs[0].set_ylabel('Mean test F1'); axs[1].invert_xaxis(); axs[2].invert_xaxis()
fig.suptitle('F1 against throughput, memory and model size (better is to the right in each panel)', fontsize=8.5, fontweight='bold')
fig.tight_layout(); fig.savefig(F + 'fig6_other_axes.png'); plt.close()

# Fig 7: calibration readings and latency
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
ax = axs[0]
ax.scatter(D.cb, D.le_med / D.groupby('cfg').le_med.transform('mean') * 100 - 100, s=16, color=BLUE, alpha=.7, label='Reading before run')
ax.scatter(D.ca, D.le_med / D.groupby('cfg').le_med.transform('mean') * 100 - 100, s=16, color=ORG, alpha=.7, marker='s', label='Reading after run')
ax.axhline(0, color='k', lw=.6); ax.set_xlabel('Calibration reading (ms)'); ax.set_ylabel('Latency vs configuration mean (%)')
ax.legend(frameon=False, fontsize=7); ax.set_title('Latency does not follow the reading'); ax.title.set_fontsize(8.5)
ax = axs[1]
ax.bar(np.arange(24) - .2, D.cb, .4, color=BLUE, alpha=.7, label='Before'); ax.bar(np.arange(24) + .2, D.ca, .4, color=ORG, alpha=.7, label='After')
ax.axhline(80, color=RED, ls='--', lw=.8); ax.text(24.3, 80, '80 ms', color=RED, fontsize=7, va='center', clip_on=False)
ax.set_xlabel('Run (order of the 24-run table)'); ax.set_ylabel('Calibration reading (ms)'); ax.set_title('Two clusters: about 50 ms and 88–99 ms'); ax.title.set_fontsize(8.5)
ax.legend(frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=2)
fig.tight_layout(); fig.savefig(F + 'fig7_calibration.png'); plt.close()
print('ok')
