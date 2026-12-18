# verify_ids.py (v1.0): (a) which player-match holds the near-threshold elimination; (b) exact val-ID equality across the four input variants.
import json, hashlib, pandas as pd
R = '/content/drive/MyDrive/XGuardian_runs/inputs_seed17/'
for m in ('tcn', 'gru'):
    d = json.load(open('/content/runs/%s_s17_a/diag_score_gap_%s.json' % (m, m)))
    r0 = sorted(d['near_threshold_eliminations'], key=lambda r: abs(r['distance_f32_to_threshold']))[0]
    dp = d['compare_with_saved']['batch_cpu']['differing_player_matches']
    print(m, 'closest elim', r0['elim_index'], r0['steamid'], r0['match_id'], 'dist %.2e' % r0['distance_f32_to_threshold'], 'above(b,s,f64)', r0['above_thr_batch'], r0['above_thr_single'], r0['above_thr_f64'], '| differing PM', [(x['steamid'], x['match_id'], x['bt_saved'], x['bt_cpu']) for x in dp])
V = ['w96_full', 'w96_reduced', 'w48_full', 'w48_reduced']
D = {v: pd.read_csv(R + v + '/val_ids.csv', dtype=str) for v in V}
base = D[V[0]]
for v in V:
    d = D[v]; h = hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()[:12]
    pm = d.groupby(['steamid', 'match_id']).size()
    print(v, 'rows', len(d), 'cols', list(d.columns), 'PMs', len(pm), 'sha', h, '| identical to w96_full (columns, order, every value):', d.equals(base))
