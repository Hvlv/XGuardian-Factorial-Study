# Runs bench_stage2.py for the 9 frozen Study 2 runs: one process per model, interleaved order, resumable, with the SAME pre-defined drift rule and environment guard as Study 1 v4.1.0 bench_queue.py.
# usage: python bench_queue_stage2.py <inputs_dir> <out_root> <bench_stage2.py> --study1_cpu "<CPU model_name of the Study 1 benchmark>" [--dry-run]
# DRIFT RULE: ratio = calibration_ms_after / calibration_ms_before > 1.25 -> attempt FLAGGED, files kept as '.attempt<k>_flagged', rerun after 30 s (max 3); then 'drift_unresolved' stays as result. Nothing is deleted.
# ENV GUARD: this session must have the Study 1 CPU model; the first accepted result fixes the Stage 2 reference (CPU, versions, threads, workload hashes) in <out_root>/bench_reference_env.json; any later mismatch stops the queue.
# DOCUMENTED DIFFERENCE: DistilBERT = 1 timed full pass + 4 extra repetitions on the first 50 player-matches; LR/XGBoost = 5 full passes (as Study 1).
import os, sys, subprocess, time, json
QUEUE_VERSION = '2.0.0-stage2'; DRIFT_LIMIT = 1.25; MAX_ATTEMPTS = 3; PAUSE_S = 30
inputs, root, bench = sys.argv[1:4]; dry = '--dry-run' in sys.argv; study1_cpu = sys.argv[sys.argv.index('--study1_cpu') + 1] if '--study1_cpu' in sys.argv else None
order = []
for k, s in enumerate((17, 42, 73)):
    for m in (('lr', 'xgb', 'bert') if k % 2 == 0 else ('bert', 'xgb', 'lr')): order.append((s, m))
assert len(order) == 9
LOG = os.path.join(root, 'bench_queue_log.jsonl'); REF = os.path.join(root, 'bench_reference_env.json')
def log(**kw):
    kw['t'] = time.strftime('%Y-%m-%d %H:%M:%S'); kw['queue_version'] = QUEUE_VERSION; print(json.dumps(kw), flush=True)
    if not dry: open(LOG, 'a').write(json.dumps(kw) + '\n')
def cpu_model():
    try: return [l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0]
    except Exception: return None
def fingerprint(r): e = r['env']; return {'cpu_model': e['cpu']['model_name'], 'torch': e['versions']['torch'], 'xgboost': e['versions']['xgboost'], 'scikit-learn': e['versions']['scikit-learn'], 'numpy': e['versions']['numpy'], 'threads': e['threads']['requested'], 'n_player_matches': r['workload']['n_player_matches'], 'n_eliminations': r['workload']['n_eliminations'], 'elimination_ids_sha256_16': r['workload']['elimination_ids_sha256_16'], 'player_match_list_sha256_16': r['workload']['player_match_list_sha256_16']}
def check_env(fp):
    if not os.path.exists(REF): json.dump(fp, open(REF, 'w'), indent=1); log(event='reference_set', **fp); return True
    ref = json.load(open(REF)); bad = {k: [ref[k], fp[k]] for k in ref if k not in ('torch', 'xgboost') and ref[k] != fp[k]}
    if bad: log(event='env_mismatch', differences=bad); return False
    return True
if dry:
    for i, (s, m) in enumerate(order, 1): print(i, s, m)
    sys.exit(0)
if study1_cpu and cpu_model() != study1_cpu: log(event='env_mismatch', where='session start', study1_cpu=study1_cpu, this_cpu=cpu_model()); sys.exit('this session has a different CPU model than the Study 1 benchmark; stop (see log)')
for i, (s, m) in enumerate(order, 1):
    run = os.path.join(root, 'seed%d' % s, m); canon = os.path.join(run, 'bench_cpu_official')
    extra = ['--repeats', '1', '--repeats_sub', '4', '--sub_pm', '50'] if m == 'bert' else ['--repeats', '5']
    cmd = ['python', '-u', bench, '--inputs', inputs, '--run', run, '--model', m, '--tag', 'official'] + extra
    if os.path.exists(canon + '.json'): log(event='skip_done', i=i, run=run); continue
    for attempt in range(1, MAX_ATTEMPTS + 1):
        t = time.time(); rc = subprocess.call(cmd, stdout=open(os.path.join(root, 'logs', 'bench_seed%d_%s.log' % (s, m)), 'a'), stderr=subprocess.STDOUT)
        if rc: log(event='failed', i=i, run=run, rc=rc, attempt=attempt); sys.exit('stopped after a failure (see log)')
        r = json.load(open(canon + '.json')); md = r['machine_drift']; ratio = md['calibration_ratio_after_over_before']; chk = r['checks']
        if not check_env(fingerprint(r)): sys.exit('stopped: environment differs from the reference (see log)')
        base = dict(i=i, run=run, attempt=attempt, seconds=round(time.time() - t), drift_ratio=round(ratio, 3), steal=md['cpu_steal_fraction_per_pass'], decision_mismatch=chk.get('n_pm_decision_mismatch_vs_saved'), max_score_diff=chk.get('max_abs_rf_score_diff_vs_saved'), median_ms_per_elim=r['latency_per_elimination_ms']['median'])
        if ratio <= DRIFT_LIMIT: log(event='accepted', **base); break
        if attempt < MAX_ATTEMPTS:
            os.rename(canon + '.json', canon + '.attempt%d_flagged.json' % attempt); os.rename(os.path.join(run, 'bench_pm_total_ms_official.npy'), os.path.join(run, 'bench_pm_total_ms_official.attempt%d_flagged.npy' % attempt))
            log(event='drift_flag_rerun', limit=DRIFT_LIMIT, **base); time.sleep(PAUSE_S)
        else: log(event='drift_unresolved', limit=DRIFT_LIMIT, **base)
