# Reference replications of the original XGuardian recipe (authors' scripts unchanged), seeded from outside.
# For each seed: Inspector.py (stage 1 + elimination aggregation, evaluates A/B/C inside the script as the authors do) ->
# Match-Preprocessing.py (x3) -> Match.py --feature_set o. A wrapper sets Python, NumPy and TensorFlow seeds, then runs the authors' file unchanged.
# The authors' scripts cannot resume. A partly finished seed folder is renamed (kept) and the seed is restarted from scratch.
import os, sys, json, time, hashlib, subprocess, shutil, platform
R = '/content/drive/MyDrive/XGuardian_runs'; S = R + '/study1_final/Study1_final/scripts/authors_repro_copies'; D = R + '/repro/stage12'; OUT = R + '/ref_repro'
SEEDS = [42, 73]; WINDOW, STRIDE = '6', '1'
DROP = 'steamid,kill_num,match_id,x,y,in_crouch,is_walking,is_strafing,weapon,distance,isCheater,angle'  # every column except the 8 model features; corrected: 'angle' must also be dropped (first version left 9 inputs) (tick,isFiring,isKilling,velocity_x/y,acceleration_x/y,angle_change)
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
def log(*a):
    with open(OUT + '/queue.log', 'a') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S UTC ', time.gmtime()) + ' '.join(str(x) for x in a) + '\n')
WRAP = '''import sys, runpy, random
import numpy as np
seed = int(sys.argv[1]); use_tf = sys.argv[2] == 'tf'; script = sys.argv[3]; sys.argv = [script] + sys.argv[4:]
random.seed(seed); np.random.seed(seed)
if use_tf:
    import tensorflow as tf; tf.keras.utils.set_random_seed(seed)
runpy.run_path(script, run_name='__main__')
'''
def run(cmd, logf):
    with open(logf, 'a') as f: f.write('$ ' + ' '.join(cmd) + '\n'); f.flush(); r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode
def main():
    os.makedirs(OUT, exist_ok=True); open(OUT + '/wrapper_seed_then_run.py', 'w').write(WRAP)
    for seed in SEEDS:
        d = '%s/seed%d' % (OUT, seed)
        if os.path.exists(d + '/done.json'): log('seed', seed, 'already done, skipping'); continue
        if os.path.exists(d): shutil.move(d, d + '_incomplete_' + time.strftime('%Y%m%d_%H%M%S')); log('seed', seed, 'partly finished folder kept and renamed; restarting from scratch')
        os.makedirs(d + '/match/out', exist_ok=True); lg = d + '/run.log'; t0 = time.time(); log('seed', seed, 'start')
        import tensorflow as tf, keras, sklearn, numpy, pandas
        info = {'seed': seed, 'seeded_from_outside': 'random.seed, numpy.random.seed, tf.keras.utils.set_random_seed; no op-determinism; authors scripts unchanged', 'window': WINDOW, 'stride': STRIDE, 'drop_columns': DROP,
                'scripts_sha256': {n: sha(S + '/' + n) for n in ['XGuardian-Inspector.py', 'XGuardian-Inspector-Match-Preprocessing.py', 'XGuardian-Inspector-Match.py']},
                'inputs_sha256': {n: sha(D + '/' + n) for n in ['Train_cleaned.csv', 'Validation_cleaned.csv', 'Test_cleaned.csv']}, 'versions': {'tensorflow': tf.__version__, 'keras': keras.__version__, 'sklearn': sklearn.__version__, 'numpy': numpy.__version__, 'pandas': pandas.__version__, 'python': platform.python_version()},
                'gpus': [g.name for g in tf.config.list_physical_devices('GPU')], 'started_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}
        json.dump(info, open(d + '/run_info.json', 'w'), indent=1)
        W = OUT + '/wrapper_seed_then_run.py'; st = d + '/stage12'
        steps = [('stage1+elimination aggregation', ['python', '-u', W, str(seed), 'tf', S + '/XGuardian-Inspector.py', D + '/Train_cleaned.csv', D + '/Validation_cleaned.csv', D + '/Test_cleaned.csv', st, WINDOW, STRIDE, DROP])]
        for nm, k in [('train', 'train'), ('val', 'val'), ('test', 'test')]:
            steps.append(('match preprocessing ' + nm, ['python', '-u', W, str(seed), 'notf', S + '/XGuardian-Inspector-Match-Preprocessing.py', st + '/aggregated_predictions_%s.csv' % k, d + '/match/match_%s.csv' % k]))
        steps.append(('match forest', ['python', '-u', W, str(seed), 'notf', S + '/XGuardian-Inspector-Match.py', '--train_path', d + '/match/match_train.csv', '--val_path', d + '/match/match_val.csv', '--test_path', d + '/match/match_test.csv', '--feature_set', 'o', '--output_dir', d + '/match/out']))
        for nm, cmd in steps:
            ts = time.time(); rc = run(cmd, lg); log('seed', seed, nm, 'rc', rc, '%.0f s' % (time.time() - ts))
            if rc != 0 or (nm.startswith('stage1') and not os.path.exists(st + '/aggregated_predictions_test.csv')): log('seed', seed, 'failure at', nm, '- stopping, no retry'); sys.exit(1)
        json.dump({'seed': seed, 'seconds': time.time() - t0, 'finished_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}, open(d + '/done.json', 'w')); log('seed', seed, 'done in %.0f s' % (time.time() - t0))
    log('all reference seeds done')
if __name__ == '__main__': main()
