# ABC supplementary queue: 4 configurations x seeds (17, 42, 73) = 12 runs, seed-major, sequential, resumable. Adapted from the Study 1 run_queue.py; only the run list and the run count differ.
# usage: python run_queue.py <inputs_root> <output_root> <pipeline.py> [--dry-run]
# A finished run (result.json present) is skipped; an interrupted run resumes from its saved state. A lock file prevents two queues running at once.
import os, sys, subprocess, time, json
inputs_root, out_root, pipeline = sys.argv[1], sys.argv[2], sys.argv[3]; dry = '--dry-run' in sys.argv
SEEDS = [17, 42, 73]; MODELS = ['gru', 'tcn']; WINDOWS = [96, 48]; FEATURES = ['full', 'reduced']
CONFIGS = [('gru', 96, 'full'), ('tcn', 96, 'full'), ('tcn', 48, 'full'), ('tcn', 48, 'reduced')]
runs = [(s, m, w, f) for s in SEEDS for (m, w, f) in CONFIGS]
assert len(runs) == 12
os.makedirs(out_root, exist_ok=True); lock = os.path.join(out_root, 'queue.lock')
if not dry:
    if os.path.exists(lock):
        try: os.kill(int(open(lock).read()), 0); sys.exit('another queue is running (lock file with a live pid): ' + lock)
        except (ProcessLookupError, ValueError): pass
    open(lock, 'w').write(str(os.getpid()))
def qlog(msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
    print(line, flush=True)
    if not dry: open(os.path.join(out_root, 'queue.log'), 'a').write(line + '\n')
try:
    for i, (s, m, w, f) in enumerate(runs, 1):
        name = 'seed%d/%s_w%d_%s' % (s, m, w, f); out = os.path.join(out_root, name)
        cmd = ['python', '-u', pipeline, '--inputs', os.path.join(inputs_root, 'w%d_%s' % (w, f)), '--model', m, '--seed', str(s), '--out', out]  # patience 50, dilations 1,2,4 are the script defaults
        assert not any(x in cmd for x in ('--pilot_pm', '--pm_frac', '--epochs', '--patience', '--dilations')), 'Study 1 runs use the script defaults'
        if dry: print(i, ' '.join(cmd)); continue
        if os.path.exists(os.path.join(out, 'result.json')): qlog('%d/12 %s already done, skipping' % (i, name)); continue
        os.makedirs(out, exist_ok=True); qlog('%d/12 %s start (resume if state exists: %s)' % (i, name, os.path.exists(os.path.join(out, 'resume', 'state.json'))))
        t = time.time(); rc = subprocess.call(cmd, stdout=open(out + '.log', 'a'), stderr=subprocess.STDOUT)
        qlog('%d/12 %s finished rc=%d in %.0f s' % (i, name, rc, time.time() - t))
        if rc != 0: qlog('stopping the queue after a failure; fix and relaunch (finished runs are skipped)'); break
finally:
    if not dry and os.path.exists(lock): os.remove(lock)
