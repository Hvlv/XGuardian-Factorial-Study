# Runs bench_cpu.py for all 24 finished Study 1 models (v2.0.0): one process per model, interleaved order, resumable, with a PRE-DEFINED machine-drift rule.
# usage: python bench_queue.py <inputs_root> <runs_root> <bench_cpu.py> [--dry-run]   (runs_root contains seed17/, seed42/, seed73/ from run_queue.py)
# ORDER: GRU/TCN alternate; the configuration order is reversed for every second seed.
# DRIFT RULE (fixed before the final benchmark, not adjustable afterwards): ratio = calibration_ms_after / calibration_ms_before of a run.
#   ratio > 1.25 -> the attempt is FLAGGED: its files are kept under an '.attempt<k>_flagged' name, the event is logged, and the model is rerun after 30 s (max 3 attempts).
#   If all 3 attempts are flagged the last one stays as the result, is logged as 'drift_unresolved', and is reported as such. Nothing is deleted or silently replaced.
# ENVIRONMENT GUARD: the first accepted result fixes the reference (CPU model, library versions, thread settings, workload hashes), stored in <runs_root>/bench_reference_env.json.
#   A later result or a new session on a different CPU model / versions / elimination IDs stops the queue ('env_mismatch'); results from different environments are never mixed.
# LOG: every event is appended to <runs_root>/bench_queue_log.jsonl.
import os, sys, subprocess, time, json
QUEUE_VERSION = '2.0.0'; DRIFT_LIMIT = 1.25; MAX_ATTEMPTS = 3; PAUSE_S = 30
inputs_root, runs_root, bench = sys.argv[1:4]; dry = '--dry-run' in sys.argv
CONF = [(w, f) for w in (96, 48) for f in ('full', 'reduced')]
order = []
for k, s in enumerate((17, 42, 73)):
    conf = CONF if k % 2 == 0 else CONF[::-1]
    for w, f in conf:
        for m in (('gru', 'tcn') if (k + CONF.index((w, f))) % 2 == 0 else ('tcn', 'gru')): order.append((s, m, w, f))
assert len(order) == 24 and len(set(order)) == 24
LOG = os.path.join(runs_root, 'bench_queue_log.jsonl'); REF = os.path.join(runs_root, 'bench_reference_env.json')
def log(**kw):
    kw['t'] = time.strftime('%Y-%m-%d %H:%M:%S'); kw['queue_version'] = QUEUE_VERSION; print(json.dumps(kw), flush=True)
    if not dry: open(LOG, 'a').write(json.dumps(kw) + '\n')
def cpu_model():
    try: return [l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0]
    except Exception: return None
def fingerprint(r): e = r['env']; return {'cpu_model': e['cpu']['model_name'], 'tensorflow': e['versions']['tensorflow'], 'keras-tcn': e['versions']['keras-tcn'], 'scikit-learn': e['versions']['scikit-learn'], 'numpy': e['versions']['numpy'], 'threads': e['threads']['requested'], 'script_version': r['script_version'], 'n_player_matches': r['workload']['n_player_matches'], 'n_eliminations': r['workload']['n_eliminations'], 'elimination_ids_sha256_16': r['workload']['elimination_ids_sha256_16'], 'player_match_list_sha256_16': r['workload']['player_match_list_sha256_16']}
def check_env(fp):
    if not os.path.exists(REF): json.dump(fp, open(REF, 'w'), indent=1); log(event='reference_set', **fp); return True
    ref = json.load(open(REF)); bad = {k: [ref[k], fp[k]] for k in ref if ref[k] != fp[k]}
    if bad: log(event='env_mismatch', differences=bad); return False
    return True
if dry:
    for i, (s, m, w, f) in enumerate(order, 1): print(i, 'python -u', bench, '--inputs', os.path.join(inputs_root, 'w%d_%s' % (w, f)), '--run', os.path.join(runs_root, 'seed%d' % s, '%s_w%d_%s' % (m, w, f)), '--model', m)
    sys.exit(0)
if os.path.exists(REF):
    ref_cpu = json.load(open(REF))['cpu_model']
    if cpu_model() != ref_cpu: log(event='env_mismatch', where='session start', reference_cpu=ref_cpu, this_cpu=cpu_model()); sys.exit('this session has a different CPU model than the reference; stop (see log)')
for i, (s, m, w, f) in enumerate(order, 1):
    run = os.path.join(runs_root, 'seed%d' % s, '%s_w%d_%s' % (m, w, f)); canon = os.path.join(run, 'cpu_benchmark_v4_threads1')
    cmd = ['python', '-u', bench, '--inputs', os.path.join(inputs_root, 'w%d_%s' % (w, f)), '--run', run, '--model', m]  # threads 1, warm-up 20, repeats 5 = script defaults
    if os.path.exists(canon + '.json'): log(event='skip_done', i=i, run=run); continue
    for attempt in range(1, MAX_ATTEMPTS + 1):
        t = time.time(); rc = subprocess.call(cmd, stdout=open(run + '.bench.log', 'a'), stderr=subprocess.STDOUT)
        if rc: log(event='failed', i=i, run=run, rc=rc, attempt=attempt); sys.exit('stopped after a failure (see log)')
        r = json.load(open(canon + '.json')); md = r['machine_drift']; ratio = md['calibration_ms_after'] / md['calibration_ms_before']; chk = r['checks']
        if not check_env(fingerprint(r)): sys.exit('stopped: environment differs from the reference (see log)')
        base = dict(i=i, run=run, attempt=attempt, seconds=round(time.time() - t), drift_ratio=round(ratio, 3), cal_before=md['calibration_ms_before'], cal_after=md['calibration_ms_after'], steal=md['cpu_steal_fraction_per_pass'], decision_mismatch=chk.get('n_pm_decision_mismatch_vs_saved'), max_score_diff=chk.get('max_abs_rf_score_diff'), median_ms_per_elim=r['latency_per_elimination_ms']['median'])
        if ratio <= DRIFT_LIMIT: log(event='accepted', **base); break
        if attempt < MAX_ATTEMPTS:
            for ext in ('.json', '_per_player_match.csv'): os.rename(canon + ext, canon + '.attempt%d_flagged%s' % (attempt, ext))
            log(event='drift_flag_rerun', limit=DRIFT_LIMIT, **base); time.sleep(PAUSE_S)
        else: log(event='drift_unresolved', limit=DRIFT_LIMIT, **base)
