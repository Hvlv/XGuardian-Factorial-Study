# ABC recovery launcher. Run after any Colab disconnect (after the user remounts Drive).
# 1) checks Drive, 2) verifies the frozen pipeline/queue hashes, 3) reinstalls the pinned packages only if the import fails,
# 4) refuses to relaunch if the queue is alive, 5) refuses to retry automatically after a logged failure (pass --after-fix once the cause is fixed),
# 6) starts the resumable queue detached. Finished runs are skipped; an interrupted run resumes from its Drive checkpoint.
import os, sys, subprocess, hashlib, json
R = '/content/drive/MyDrive/XGuardian_runs'; O = R + '/abc_runs'; C = O + '/code'
assert os.path.isdir(O), 'Drive is not mounted (the user must approve the mount first)'
sh = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
man = json.load(open(O + '/protocol_frozen.json'))
assert sh(C + '/study1_pipeline.py') == man['pipeline_sha256'], 'pipeline differs from the frozen protocol'
assert sh(C + '/abc_queue.py') == man['queue_sha256'], 'queue differs from the frozen protocol'
def imp_ok(): return subprocess.run(['python', '-c', 'import tensorflow, keras; from tcn import TCN'], capture_output=True).returncode == 0
if not imp_ok():
    subprocess.run('pip install -q keras==3.13.2 keras-tcn==3.5.6 threadpoolctl==3.7.0', shell=True, check=True)
    assert imp_ok(), 'tensorflow/keras/tcn import still fails after the pinned install'
try: os.kill(int(open(O + '/queue.lock').read()), 0); print('queue already running'); sys.exit(0)
except (OSError, ValueError): pass
last = open(O + '/queue.log').read().strip().split(chr(10))[-1] if os.path.exists(O + '/queue.log') else ''
if 'failure' in last and '--after-fix' not in sys.argv: sys.exit('last queue event was a failure; investigate, then relaunch with --after-fix. No automatic retry.')
subprocess.Popen('nohup python -u ' + C + '/abc_queue.py ' + R + '/abc_inputs ' + O + ' ' + C + '/study1_pipeline.py >> ' + O + '/queue.stdout 2>&1 &', shell=True, start_new_session=True)
print('queue launched (resumes; finished runs are skipped)')
