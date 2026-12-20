import os
"""E2: Store replenishment simulation on M5 demand, comparing integration levels (layer ablation).
Simulation window: d_1886 to d_1941 (56 days: validation fold 2 + test), all forecasts out-of-sample.
"""
import json, sys, numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
P = pd.read_pickle(f'{R}/preds.pkl')
START, END = 1886, 1941
import os
DIS_START, DIS_LEN = 1893, 14
DIS_SHARE = float(os.environ.get('DIS_SHARE', 0.18))
L_NOM = int(os.environ.get('L_NOM', 2)); L_DIS = L_NOM + 7
Z = float(os.environ.get('Z', 1.65))
TAG = os.environ.get('TAG', '')
P_ERR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05   # daily probability of a record discrepancy without IoT

sids = sorted(P.sid.unique())
def mat(col, d0, d1):
    m = P[(P.d >= d0) & (P.d <= d1)].pivot(index='sid', columns='d', values=col)
    return m.loc[sids].values
Y = mat('y', START, END)                  # demand, shape (n, 56)
F = {c: mat(c, START, END) for c in ['snaive', 'stack']}
# forecast error scale per series and method from fold 1 (d_1858 to d_1885), out-of-sample
SIG = {c: np.sqrt(np.mean((mat(c, 1858, 1885) - mat('y', 1858, 1885)) ** 2, axis=1)) for c in F}
MEAN_D = mat('y', 1858, 1885).mean(axis=1)
n, T = Y.shape

def simulate(fc, iot, stream, seed):
    review = 1 if stream else 7
    """fc: forecast column; iot: accurate inventory record (RFID / smart shelf);
    stream: event streaming (daily replenishment on same-day data, immediate supplier ETA alerts)."""
    rng = np.random.default_rng(seed)
    dis = rng.random(n) < DIS_SHARE
    f, sig = F[fc], SIG[fc]
    on = np.ceil(f[:, :L_NOM + review].sum(axis=1) + Z * sig * np.sqrt(L_NOM + review))  # initial stock
    rec = on.copy()                          # recorded on-hand (differs from true without IoT)
    pipeline = []                            # (arrival_day, sid_index array, qty array)
    known_dis = np.zeros(n, bool)            # does the planner know about the disruption?
    lost = np.zeros((n, T)); onh = np.zeros((n, T)); sold = np.zeros((n, T))
    for t in range(T):
        day = START + t
        in_dis = dis & (DIS_START <= day < DIS_START + DIS_LEN)
        # receipts
        arr = np.zeros(n)
        for a, q in [p for p in pipeline if p[0] == t]:
            arr += q
        pipeline = [p for p in pipeline if p[0] != t]
        on += arr; rec += arr
        # demand
        s = np.minimum(on, Y[:, t]); lost[:, t] = Y[:, t] - s; sold[:, t] = s
        on -= s; rec -= s
        if not iot:   # unrecorded shrink, misplacement and scan errors accumulate in the record
            hit = rng.random(n) < P_ERR
            delta = rng.poisson(2, n) * np.where(rng.random(n) < 0.5, -1, 1)
            on = np.maximum(on - np.where(hit & (delta < 0), -delta, 0), 0)   # physical loss not recorded
            rec = rec + np.where(hit & (delta > 0), delta, 0)                  # phantom stock recorded
            if (t + 1) % 28 == 0:            # monthly cycle count corrects the record
                rec = on.copy()
        onh[:, t] = on
        # disruption knowledge
        if stream:
            known_dis = in_dis.copy()        # supplier ETA events arrive on the event bus immediately
        else:                                # learned only when an expected shipment is overdue
            known_dis = dis & (DIS_START + L_NOM + 1 <= day < DIS_START + DIS_LEN + L_DIS)
        # ordering
        if t % review == 0:
            pos_rec = on.copy() if iot else rec.copy()
            if not stream and t > 0:         # batch feed: planner sees the position as of yesterday
                pos_rec = pos_rec + s
            pipe = sum((q for a, q in pipeline), np.zeros(n))
            L = np.where(known_dis, L_DIS, L_NOM)
            horizon = L + review
            fsum = np.array([f[i, t:min(T, t + h)].sum() + max(0, t + h - T) * f[i, -1] for i, h in enumerate(horizon)])
            S = np.ceil(fsum + Z * sig * np.sqrt(horizon))
            q = np.maximum(0, S - pos_rec - pipe)
            lead = np.where(in_dis, L_DIS, L_NOM)
            for Ld in np.unique(lead):
                m = lead == Ld
                pipeline.append((t + int(Ld), np.where(m, q, 0)))
    fill = 1 - lost.sum() / Y.sum()
    so_rate = (lost > 0).mean()
    avg_inv = onh.mean()
    turn = 365 * sold.mean() / avg_inv
    over = (onh > 14 * MEAN_D[:, None]).mean()
    w = slice(DIS_START - START, DIS_START - START + DIS_LEN + L_DIS)
    dfill = 1 - lost[dis, w].sum() / max(Y[dis, w].sum(), 1)
    return dict(fill_rate=100 * fill, stockout_days=100 * so_rate, avg_on_hand=avg_inv, turnover=turn,
                overstock_days=100 * over, disrupted_fill=100 * dfill)

CONFIGS = {
    'A_baseline':          ('snaive', False, False),
    'A2_iot_only':         ('snaive', True, False),
    'B_iot_streaming':     ('snaive', True, True),
    'C_ml_only':           ('stack', False, False),
    'D_full_iot_stream_ml':('stack', True, True),
}
res = {}
for name, (fc, iot, st) in CONFIGS.items():
    runs = [simulate(fc, iot, st, s) for s in range(10)]
    res[name] = {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs], ddof=1))] for k in runs[0]}
    print(name, {k: [round(x, 2) for x in v] for k, v in res[name].items()}, flush=True)
json.dump(res, open(f'{R}/e2_inventory_p{P_ERR}{TAG}.json', 'w'), indent=1)
