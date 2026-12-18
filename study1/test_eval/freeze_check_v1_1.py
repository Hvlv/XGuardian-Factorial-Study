# freeze_check.py v1.1 (agg_dim = 4*(1+6*F): 4 stats x (prob + W*F window features), W=6) (Study 1, before test evaluation). READ-ONLY on training artifacts. Does NOT read test features or labels.
# (a) all 24 runs have complete artifacts, (b) settings are identical to the frozen protocol, (c) thresholds are consistent,
# (d) SHA-256 of every frozen artifact is written to a new manifest, (e) the four input variants share the same test partition
# (SHA-256 of the raw test_ids.csv bytes; the file is hashed, not parsed; test_X/test_y only get a size check).
import os, sys, json, glob, hashlib, time
R = '/content/drive/MyDrive/XGuardian_runs'; Q = R + '/study1_runs'; I = R + '/inputs_seed17'; OUT = R + '/study1_test'
ART = ['stage1_best.weights.h5', 'elimination_mlp.weights.h5', 'random_forest.joblib', 'frozen_params.json', 'result.json', 'stage1_done.json', 'player_match_val_scores.csv']
def sha(p, n=None):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
os.makedirs(OUT, exist_ok=True)
ts = time.strftime('%Y%m%d_%H%M%S', time.gmtime()); mp = OUT + '/freeze_manifest_%s.json' % ts
assert not os.path.exists(mp)
problems = []; runs = {}
for seed in (17, 42, 73):
    for m in ('gru', 'tcn'):
        for w in (96, 48):
            for f in ('full', 'reduced'):
                name = '%s_w%d_%s' % (m, w, f); key = 'seed%d/%s' % (seed, name); d = '%s/seed%d/%s' % (Q, seed, name)
                miss = [a for a in ART if not os.path.exists(d + '/' + a)]
                if miss: problems.append((key, 'missing', miss)); continue
                r = json.load(open(d + '/result.json')); fp = json.load(open(d + '/frozen_params.json')); sd = json.load(open(d + '/stage1_done.json'))
                chk = {'model': r['model'] == m, 'seed': r['seed'] == seed, 'inputs': r['inputs'].rstrip('/').endswith('inputs_seed17/w%d_%s' % (w, f)),
                       'dilations': (r['dilations'] == [1, 2, 4]) if m == 'tcn' else (r['dilations'] is None), 'patience': r['patience'] == 50, 'deterministic': r['deterministic'] is True,
                       'n_features': r['n_features'] == (8 if f == 'full' else 6), 'subwindows': r['subwindows_per_elim'] == (91 if w == 96 else 43),
                       'thr_elim_equal': abs(fp['elim_threshold'] - r['elim_threshold']) == 0, 'thr_pm_equal': abs(fp['pm_threshold_val'] - r['pm_threshold_val']) == 0,
                       'best_epoch_equal': sd['best_epoch'] == r['stage1_best_epoch'], 'epochs_equal': sd['epochs_total'] == r['stage1_epochs_total'],
                       'stopped_by_early_stopping': r['stage1_epochs_total'] < 500, 'agg_dim': r['agg_input_dim'] == 4 * (1 + 6 * r['n_features']),
                       'val_n': r['n_player_match']['val'] == 820}
                bad = [k for k, v in chk.items() if not v]
                if bad: problems.append((key, 'setting mismatch', bad))
                runs[key] = {'dir': d, 'model': m, 'win': w, 'feat': f, 'seed': seed, 'n_features': r['n_features'], 'elim_threshold': fp['elim_threshold'], 'pm_threshold_val': fp['pm_threshold_val'],
                             'resumes_at_epoch': r.get('resumes_at_epoch'), 'epochs': r['stage1_epochs_total'], 'best_epoch': r['stage1_best_epoch'],
                             'sha256': {a: sha(d + '/' + a) for a in ART}, 'mtime_utc': {a: time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(os.path.getmtime(d + '/' + a))) for a in ART}, 'checks_ok': not bad}
                lg = d + '.log'
                if os.path.exists(lg) and 'Traceback' in open(lg, errors='ignore').read(): problems.append((key, 'traceback in log', lg))
part = {}
for v in ('w96_full', 'w96_reduced', 'w48_full', 'w48_reduced'):
    p = '%s/%s/test_ids.csv' % (I, v); part[v] = {'test_ids_sha256': sha(p), 'test_ids_bytes': os.path.getsize(p), 'test_X_bytes': os.path.getsize('%s/%s/test_X.npy' % (I, v)), 'test_y_bytes': os.path.getsize('%s/%s/test_y.npy' % (I, v))}
same = len({x['test_ids_sha256'] for x in part.values()}) == 1
if not same: problems.append(('partition', 'test_ids.csv differs across variants', part))
li = sorted(glob.glob(Q + '/launch_info_*.json')); launch = [(os.path.basename(x), json.load(open(x))) for x in li]
man = {'created_utc': ts, 'script': 'freeze_check.py v1.1 (agg_dim = 4*(1+6*F): 4 stats x (prob + W*F window features), W=6)', 'n_runs_found': len(runs), 'problems': problems, 'same_test_partition_all_variants': same, 'test_partition': part,
       'runs': runs, 'launch_info': {k: {a: b for a, b in v.items() if a in ('command', 'pipeline_sha12', 'queue_sha12', 'gpu', 'settings')} for k, v in launch}}
json.dump(man, open(mp, 'x'), indent=1)
print('freeze manifest:', mp); print('runs with complete artifacts and matching settings: %d of 24' % sum(1 for r in runs.values() if r['checks_ok']))
print('same test_ids.csv bytes across the 4 variants:', same, '|', {v: x['test_ids_sha256'][:12] for v, x in part.items()})
print('resumed runs:', {k: r['resumes_at_epoch'] for k, r in runs.items() if r['resumes_at_epoch']})
print('PROBLEMS:', problems or 'none'); print('manifest sha256:', sha(mp)[:16])
