import json
for m in ('tcn', 'gru'):
    d = json.load(open('/content/runs/%s_s17_a/diag_score_gap_%s.json' % (m, m)))
    print(m, '| stage1 diff %.1e, agg diff %.1e, mlp diff %.1e' % (d['stage1_max_abs_diff_single_vs_batch'], d['agg_max_abs_diff'], d['mlp_max_abs_diff']), '| elimination decisions that differ single-vs-batch:', d['elim_decisions_differ_single_vs_batch'])
    print('   eliminations within 1e-6 / 1e-4 / 1e-3 of the threshold:', d['n_elim_within_1e-6_of_threshold'], d['n_elim_within_1e-4_of_threshold'], d['n_elim_within_1e-3_of_threshold'], '| threshold', d['elim_threshold'])
    for k, v in d['compare_with_saved'].items():
        print('   vs saved,', k, '| max score diff %.2e' % v['max_abs_score_diff'], '| n score diff>1e-3:', v['n_score_diff_gt_1e-3'], '| binary counts differ:', v['n_binary_count_differs'], '| decisions differ:', v['n_decision_differs_at_pm_threshold'], '| max input diff %.1e' % v['max_abs_diff_original_prediction_avg'])
        for r in v['differing_player_matches']: print('      differing player-match: elims', r['tot_saved'], 'saved true-count', r['bt_saved'], 'cpu true-count', r['bt_cpu'], 'saved score %.4f cpu score %.4f' % (r['rf_score'], r['rf_cpu']))
    print('   float64 vs float32 disagreements near threshold: batch', d['near_threshold_f64_vs_f32_batch_disagree'], 'single', d['near_threshold_f64_vs_f32_single_disagree'])
    print('   closest 3 (idx, f32 batch, f32 single, f64):', [(r['elim_index'], round(r['q_batch_f32'], 9), round(r['q_single_f32'], 9), round(r['q_f64'], 9)) for r in sorted(d['near_threshold_eliminations'], key=lambda r: abs(r['distance_f32_to_threshold']))[:3]])
