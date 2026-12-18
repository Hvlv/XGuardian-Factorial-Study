# Runs the pipeline in-process and records every file the process opens; fails if any test-partition file is opened.
import sys, runpy, os
opened = set()
def hook(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)) and not isinstance(args[0], int):
        p = args[0].decode() if isinstance(args[0], bytes) else args[0]
        if 'syn_inputs' in p or 'inputs_seed17' in p: opened.add(os.path.basename(os.path.dirname(p)) + '/' + os.path.basename(p))
sys.addaudithook(hook)
sys.argv = ['study1_pipeline.py'] + sys.argv[1:]
try: runpy.run_path('study1_pipeline.py', run_name='__main__')
finally:
    print('FILES OPENED UNDER THE INPUT DIRECTORY:', sorted(opened))
    bad = [f for f in opened if 'test' in f.lower()]
    print('TEST-PARTITION FILES OPENED:', bad); assert not bad
