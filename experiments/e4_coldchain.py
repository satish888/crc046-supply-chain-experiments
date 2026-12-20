import os
"""E4: Cold chain exposure estimation under irregular sampling (Algorithm 1 vs fixed one-minute counting)."""
import json, numpy as np
from scipy.signal import lfilter
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
LO, HI = 0.0, 4.0                 # chilled class
TRACE_MIN = 8 * 60                # 8-hour shipment leg
DT = 10                           # ground-truth grid, seconds
MAX_GAP = 300; LIMIT_MIN = 30.0
import os
MIX = [float(x) for x in os.environ.get('MIX', '0.7,0.2,0.1').split(',')]
OUTAGE = float(os.environ.get('OUTAGE', 0.4))
LOSS = float(os.environ.get('LOSS', 0.03))
TAG = os.environ.get('TAG', '')

def one_trace(rng):
    n = TRACE_MIN * 60 // DT
    # true temperature: AR(1) around 2.5 C plus excursion events with ramps
    eps = rng.normal(0, 0.05, n); eps[0] = 0
    x = 2.5 + lfilter([1.0], [1.0, -0.995], eps)
    for _ in range(rng.poisson(0.8)):
        start = rng.integers(0, n); dur = int(rng.exponential(20 * 60) / DT) + 6
        amp = rng.uniform(1.5, 7.0); ramp = max(3, dur // 4)
        prof = np.concatenate([np.linspace(0, amp, ramp), np.full(max(dur - 2 * ramp, 1), amp), np.linspace(amp, 0, ramp)])
        e = min(n, start + len(prof)); x[start:e] += prof[:e - start]
    t = np.arange(n) * DT
    true_exp = ((x < LO) | (x > HI)).sum() * DT / 60.0
    # sensor sampling: device interval 60 s (70%), 120 s (20%) or 300 s (10%), with 10% jitter
    base = rng.choice([60, 120, 300], p=MIX)
    ts = [0.0]
    while ts[-1] < t[-1]:
        ts.append(ts[-1] + base * rng.lognormal(0, 0.1))
    ts = np.array(ts[:-1])
    keep = rng.random(len(ts)) > LOSS                     # 3% random packet loss
    for _ in range(rng.poisson(OUTAGE)):                     # gateway outages, 5 to 40 minutes
        a = rng.uniform(0, t[-1]); b = a + rng.uniform(5, 40) * 60
        keep &= ~((ts >= a) & (ts <= b))
    ts = ts[keep]
    xs = np.interp(ts, t, x) + rng.normal(0, 0.1, len(ts))  # sensor noise 0.1 C
    return true_exp, base, ts, xs

def count_method(ts, xs):
    return float(((xs < LO) | (xs > HI)).sum() * 1.0)

def elapsed_method(ts, xs):
    out = (xs < LO) | (xs > HI)
    dt = np.diff(ts) / 60.0
    both = out[:-1] & out[1:]; one = out[:-1] ^ out[1:]
    gap = np.diff(ts) > MAX_GAP
    exp = np.where(gap, np.where(out[:-1] | out[1:], dt, 0), np.where(both, dt, np.where(one, dt / 2, 0)))
    return float(exp.sum()), float(dt[gap].sum())

def run(seed, n=2000):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        te, base, ts, xs = one_trace(rng)
        c = count_method(ts, xs); e, unk = elapsed_method(ts, xs)
        rows.append((te, base, c, e, unk))
    a = np.array(rows)
    te, base, c, e, unk = a.T
    def stats(est):
        err = est - te
        pos = te > LIMIT_MIN
        return dict(MAE=float(np.mean(np.abs(err))), bias=float(np.mean(err)),
                    FNR=float(np.mean(est[pos] <= LIMIT_MIN)) if pos.any() else None,
                    FPR=float(np.mean(est[~pos] > LIMIT_MIN)))
    res = dict(count=stats(c), elapsed=stats(e), share_exceeding=float(np.mean(te > LIMIT_MIN)),
               share_with_gap=float(np.mean(unk > 0)), mean_true=float(np.mean(te)))
    for b in [60, 120, 300]:
        m = base == b
        res[f'MAE_count_{b}s'] = float(np.mean(np.abs(c[m] - te[m]))) if m.any() else float('nan')
        res[f'MAE_elapsed_{b}s'] = float(np.mean(np.abs(e[m] - te[m]))) if m.any() else float('nan')
    return res

if __name__ == '__main__':
    runs = [run(s) for s in range(5)]
    def agg(path):
        v = [eval('r' + path) for r in runs]
        return [float(np.mean(v)), float(np.std(v, ddof=1))]
    keys = ["['count']['MAE']", "['elapsed']['MAE']", "['count']['bias']", "['elapsed']['bias']",
            "['count']['FNR']", "['elapsed']['FNR']", "['count']['FPR']", "['elapsed']['FPR']",
            "['share_exceeding']", "['share_with_gap']", "['mean_true']",
            "['MAE_count_60s']", "['MAE_elapsed_60s']", "['MAE_count_120s']", "['MAE_elapsed_120s']", "['MAE_count_300s']", "['MAE_elapsed_300s']"]
    summary = {k: agg(k) for k in keys}
    json.dump(dict(runs=runs, summary=summary), open(f'{R}/e4_coldchain{TAG}.json', 'w'), indent=1)
    for k, v in summary.items():
        print(k, [round(x, 3) for x in v])
