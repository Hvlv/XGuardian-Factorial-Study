"""Study 2 CPU benchmark: matched first-pass summary (no new measurements).
Reads, per seed and model, bench_cpu_official.json and bench_pm_total_ms_official.npy
(per-player-match total latency in ms, shape [passes, 820]; row 0 = first timed full pass).
Writes first_pass_latency_per_seed.csv (aggregates only; no player identifiers are read or written).
usage: python first_pass_latency.py <bench_root containing seed*/{lr,xgb,bert}/> <out_csv>"""
import sys, json, os, numpy as np, csv
root, out = sys.argv[1], sys.argv[2]
rows = []
for s in (17, 42, 73):
    for m in ('lr', 'xgb', 'bert'):
        d = os.path.join(root, 'seed%d' % s, m)
        j = json.load(open(os.path.join(d, 'bench_cpu_official.json')))
        a = np.load(os.path.join(d, 'bench_pm_total_ms_official.npy'))
        R, n_pm = a.shape
        rows.append({
            'seed': s, 'model': m, 'n_full_passes': R, 'n_player_matches': n_pm, 'n_eliminations': j['workload']['n_eliminations'],
            'first_pass_pm_median_ms': round(float(np.median(a[0])), 3),
            'first_pass_total_s': round(float(j['repetition_spread']['total_s_per_pass'][0]), 3),
            'all_pass_pm_median_ms_reported': round(float(np.median(np.median(a, 0))), 3),
            'per_pass_pm_median_ms': ' '.join('%.2f' % float(np.median(a[r])) for r in range(R)),
            'first_pass_vs_reported_pct': round((float(np.median(a[0])) / float(np.median(np.median(a, 0))) - 1) * 100, 1)})
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for m in ('lr', 'xgb', 'bert'):
    r = [x for x in rows if x['model'] == m]
    print(m, 'first-pass PM median (mean over seeds) %.3f ms | reported %.3f ms' % (np.mean([x['first_pass_pm_median_ms'] for x in r]), np.mean([x['all_pass_pm_median_ms_reported'] for x in r])))
b = np.mean([x['first_pass_pm_median_ms'] for x in rows if x['model'] == 'bert'])
for m in ('lr', 'xgb'):
    print('first-pass ratio DistilBERT/%s = %.1f' % (m, b / np.mean([x['first_pass_pm_median_ms'] for x in rows if x['model'] == m])))
