import os
import json, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
out = pd.read_pickle(f'{R}/preds_raw.pkl')
O1, O2, OT = 1858, 1886, 1914
SEEDS = [0, 1, 2, 3, 4]

def fit_w(df, xcol):
    m = Ridge(alpha=1.0, positive=True, fit_intercept=False).fit(df[[xcol, 'prophet']], df.y)
    return m.coef_

def period(o):
    return (out.d >= o) & (out.d < o + 28)

weights = {}
for s in SEEDS:
    x = f'xgb_s{s}'
    f1, f2 = out[period(O1)], out[period(O2)]
    w_f1 = fit_w(f2, x); w_f2 = fit_w(f1, x); w_t = fit_w(pd.concat([f1, f2]), x)
    weights[s] = dict(fold1=w_f1.tolist(), fold2=w_f2.tolist(), test=w_t.tolist())
    st = np.full(len(out), np.nan)
    for o, w in [(O1, w_f1), (O2, w_f2), (OT, w_t)]:
        m = period(o).values
        st[m] = np.clip(out.loc[m, x].values * w[0] + out.loc[m, 'prophet'].values * w[1], 0, None)
    out[f'stack_s{s}'] = st
out['xgb'] = out[[f'xgb_s{s}' for s in SEEDS]].mean(axis=1)
out['stack'] = out[[f'stack_s{s}' for s in SEEDS]].mean(axis=1)
out.to_pickle(f'{R}/preds.pkl')

# RMSSE scale per series: mean squared one-step difference over training history before the test origin
sales = pd.read_csv(f'{D}/sales_train_evaluation.csv')
sales['sid'] = sales.item_id + '_' + sales.store_id
sales = sales[sales.sid.isin(out.sid.unique())].set_index('sid')
hist = sales[[f'd_{i}' for i in range(1, OT)]].values.astype(float)
scale = {}
for sid, row in zip(sales.index, hist):
    nz = np.argmax(row > 0)
    scale[sid] = np.mean(np.diff(row[nz:]) ** 2)

def metrics(df, col):
    e = df[col] - df.y
    wape = e.abs().sum() / df.y.sum()
    bias = e.sum() / df.y.sum()
    rm = df.assign(se=e ** 2).groupby('sid').se.mean()
    rmsse = np.mean([np.sqrt(v / scale[s]) for s, v in rm.items()])
    return dict(WAPE=100 * wape, bias=100 * bias, RMSSE=rmsse)

te = out[period(OT)]
res = {}
for col in ['snaive', 'ma28', 'prophet', 'xgb', 'stack']:
    res[col] = metrics(te, col)
for kind in ['xgb', 'stack']:
    per = [metrics(te, f'{kind}_s{s}') for s in SEEDS]
    res[kind + '_seed_sd'] = {k: float(np.std([p[k] for p in per], ddof=1)) for k in per[0]}
    res[kind + '_seed_mean'] = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
# also validation folds (out-of-sample) for robustness
for o, nm in [(O1, 'fold1'), (O2, 'fold2')]:
    v = out[period(o)]
    res[nm] = {c: metrics(v, c) for c in ['snaive', 'ma28', 'prophet', 'xgb', 'stack']}
# by category, test
res['by_cat'] = {cat: {c: metrics(te[te.cat_id == cat], c)['WAPE'] for c in ['snaive', 'prophet', 'xgb', 'stack']} for cat in te.cat_id.unique()}
# bootstrap over series: WAPE(stack) - WAPE(xgb), and stack vs snaive
rng = np.random.default_rng(7)
sids = te.sid.unique()
agg = te.assign(es=(te['stack'] - te.y).abs(), ex=(te['xgb'] - te.y).abs(), en=(te['snaive'] - te.y).abs()).groupby('sid')[['es', 'ex', 'en', 'y']].sum()
diffs, diffn = [], []
for _ in range(2000):
    b = agg.loc[rng.choice(sids, len(sids))]
    diffs.append(100 * (b.es.sum() - b.ex.sum()) / b.y.sum())
    diffn.append(100 * (b.es.sum() - b.en.sum()) / b.y.sum())
res['boot_stack_minus_xgb_WAPE_CI95'] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
res['boot_stack_minus_snaive_WAPE_CI95'] = [float(np.percentile(diffn, 2.5)), float(np.percentile(diffn, 97.5))]
res['weights'] = weights
res['test_days'] = [OT, OT + 27]
json.dump(res, open(f'{R}/e1_metrics.json', 'w'), indent=1, default=float)
for k in ['snaive', 'ma28', 'prophet', 'xgb', 'stack']:
    print(k, {a: round(b, 3) for a, b in res[k].items()})
print('sd', res['xgb_seed_sd'], res['stack_seed_sd'])
print('fold1', {c: round(v['WAPE'], 2) for c, v in res['fold1'].items()})
print('fold2', {c: round(v['WAPE'], 2) for c, v in res['fold2'].items()})
print(res['by_cat']); print(res['boot_stack_minus_xgb_WAPE_CI95'], res['boot_stack_minus_snaive_WAPE_CI95'])
print('weights test seed0', weights[0]['test'])
