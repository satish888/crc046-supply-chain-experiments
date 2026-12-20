"""Sensitivity analysis: reruns E2, E3, E4 under alternative assumptions and summarizes key findings."""
import os, sys, json, subprocess
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
out = {}
def run(script, env, args=()):
    e = dict(os.environ, **env); subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), script), *args], env=e, check=True, capture_output=True)
# E2
for tag, env in [('L1', dict(L_NOM='1')), ('L4', dict(L_NOM='4')), ('D10', dict(DIS_SHARE='0.10')), ('D30', dict(DIS_SHARE='0.30')),
                 ('Z128', dict(Z='1.28')), ('Z205', dict(Z='2.05'))]:
    run('e2_inventory.py', dict(env, TAG='_' + tag), ['0.05'])
    r = json.load(open(f'{R}/e2_inventory_p0.05_{tag}.json'))
    g = lambda c, k: r[c][k][0]
    out['E2_' + tag] = dict(
        stream_inv_change=100 * (g('B_iot_streaming', 'avg_on_hand') / g('A2_iot_only', 'avg_on_hand') - 1),
        stream_fill_change=g('B_iot_streaming', 'fill_rate') - g('A2_iot_only', 'fill_rate'),
        ml_batch_inv=100 * (g('C_ml_only', 'avg_on_hand') / g('A_baseline', 'avg_on_hand') - 1),
        ml_batch_fill=g('C_ml_only', 'fill_rate') - g('A_baseline', 'fill_rate'),
        ml_stream_inv=100 * (g('D_full_iot_stream_ml', 'avg_on_hand') / g('B_iot_streaming', 'avg_on_hand') - 1),
        ml_stream_fill=g('D_full_iot_stream_ml', 'fill_rate') - g('B_iot_streaming', 'fill_rate'),
        fill_A=g('A_baseline', 'fill_rate'), fill_D=g('D_full_iot_stream_ml', 'fill_rate'))
# E3 (overload scenario)
for tag, env in [('base', {}), ('fast', dict(SVC_LO='60', SVC_HI='180')), ('slow', dict(SVC_LO='150', SVC_HI='450')),
                 ('noise0', dict(NOISE='0.0')), ('noise30', dict(NOISE='0.30')), ('heavy15', dict(HEAVY='0.15')), ('heavy35', dict(HEAVY='0.35'))]:
    run('e3_robots.py', dict(env, SCEN='over', TAG='_' + tag))
    r = json.load(open(f'{R}/e3_robots_{tag}.json'))
    k = lambda p, m: r[f'0.9_1.6_{p}'][m][0]
    out['E3_' + tag] = {f'{p}_{m}': k(p, m) for p in ['fifo', 'edf', 'alg3'] for m in ['on_time', 'impact_weighted_late']}
    out['E3_' + tag]['payload_gain'] = 100 * (k('fifo', 'throughput_per_h') / k('fifo_block', 'throughput_per_h') - 1)
# E4
for tag, env in [('all60', dict(MIX='1,0,0')), ('all120', dict(MIX='0,1,0')), ('noout', dict(OUTAGE='0')), ('hiout', dict(OUTAGE='1.0')), ('loss10', dict(LOSS='0.10'))]:
    run('e4_coldchain.py', dict(env, TAG='_' + tag))
    s = json.load(open(f'{R}/e4_coldchain_{tag}.json'))['summary']
    out['E4_' + tag] = {k: s[k][0] for k in ["['count']['FNR']", "['elapsed']['FNR']", "['count']['MAE']", "['elapsed']['MAE']", "['elapsed']['FPR']"]}
json.dump(out, open(f'{R}/sensitivity.json', 'w'), indent=1)
for k, v in out.items():
    print(k, {a: round(b, 2) for a, b in v.items()})
