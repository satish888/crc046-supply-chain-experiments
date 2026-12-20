"""E1: Stacked demand forecasting on M5 (Algorithm 2), with rolling-origin validation.
Outputs: results/e1_metrics.json, results/preds.parquet
"""
import json, os, time, logging, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
import xgboost as xgb
warnings.filterwarnings('ignore')
logging.getLogger('cmdstanpy').disabled = True
logging.getLogger('prophet').setLevel(logging.ERROR)
from prophet import Prophet
from concurrent.futures import ProcessPoolExecutor

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'); R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); os.makedirs(R, exist_ok=True)
SEED = 42
STORES = ['CA_1', 'TX_1', 'WI_1']
TRAIN_START = 1186          # d_1186 (two years before the first origin)
ORIGINS = [1858, 1886, 1914]  # fold 1, fold 2 (validation), test
H = 28

t0 = time.time()
sales = pd.read_csv(f'{D}/sales_train_evaluation.csv')
cal = pd.read_csv(f'{D}/calendar.csv'); cal['d'] = np.arange(1, len(cal) + 1)
prices = pd.read_csv(f'{D}/sell_prices.csv')
dcols = [f'd_{i}' for i in range(1, 1942)]

# ---- series selection: items selling >= 1 unit/day on average in the year before the first origin, in all three stores
sub = sales[sales.store_id.isin(STORES)].copy()
recent = sub[[f'd_{i}' for i in range(1858 - 365, 1858)]].mean(axis=1)
sub['recent'] = recent.values
ok = sub.groupby('item_id').recent.min()
eligible = ok[ok >= 1.0].index
items = sub[sub.item_id.isin(eligible)].drop_duplicates('item_id')[['item_id', 'cat_id']]
rng = np.random.default_rng(SEED)
share = {'FOODS': 40, 'HOUSEHOLD': 30, 'HOBBIES': 30}
chosen = []
for cat, n in share.items():
    pool = items[items.cat_id == cat].item_id.values
    chosen += list(rng.choice(pool, size=min(n, len(pool)), replace=False))
sub = sub[sub.item_id.isin(chosen)].reset_index(drop=True)
sub['sid'] = sub.item_id + '_' + sub.store_id
print('series', len(sub), 'eligible items', len(eligible), {c: (items.cat_id == c).sum() for c in share})

# ---- long format
long = sub.melt(id_vars=['sid', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id'], value_vars=dcols, var_name='dn', value_name='y')
long['d'] = long.dn.str[2:].astype(int); long = long.drop(columns='dn')
long = long[long.d >= TRAIN_START - 70].sort_values(['sid', 'd']).reset_index(drop=True)
long = long.merge(cal[['d', 'date', 'wm_yr_wk', 'wday', 'month', 'event_name_1', 'snap_CA', 'snap_TX', 'snap_WI']], on='d', how='left')
long = long.merge(prices, on=['store_id', 'item_id', 'wm_yr_wk'], how='left')
long['sell_price'] = long.groupby('sid').sell_price.transform(lambda s: s.ffill().bfill())
long['price_rel'] = long.sell_price / long.groupby('sid').sell_price.transform('max')
long['event'] = long.event_name_1.notna().astype(int)
long['snap'] = np.select([long.state_id == 'CA', long.state_id == 'TX'], [long.snap_CA, long.snap_TX], long.snap_WI)
long['week'] = pd.to_datetime(long.date).dt.isocalendar().week.astype(int)
g = long.groupby('sid').y
for L in [28, 35, 42, 49, 56]:
    long[f'lag_{L}'] = g.shift(L)
s28 = g.shift(28)
for wdw in [7, 28]:
    long[f'rmean_{wdw}'] = s28.groupby(long.sid).transform(lambda s: s.rolling(wdw).mean())
    long[f'rstd_{wdw}'] = s28.groupby(long.sid).transform(lambda s: s.rolling(wdw).std())
for c in ['dept_id', 'store_id', 'cat_id']:
    long[c + '_code'] = long[c].astype('category').cat.codes
FEATS = [f'lag_{L}' for L in [28, 35, 42, 49, 56]] + ['rmean_7', 'rstd_7', 'rmean_28', 'rstd_28', 'wday', 'week', 'month',
         'event', 'snap', 'sell_price', 'price_rel', 'dept_id_code', 'store_id_code', 'cat_id_code']
long = long[long.d >= TRAIN_START].reset_index(drop=True)
print('rows', len(long), 'prep s', round(time.time() - t0, 1))

def xgb_fit_predict(origin, seed):
    tr = long[(long.d < origin)].dropna(subset=FEATS[:9])
    te = long[(long.d >= origin) & (long.d < origin + H)]
    m = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                         objective='reg:tweedie', tweedie_variance_power=1.1, random_state=seed, n_jobs=2, tree_method='hist')
    m.fit(tr[FEATS], tr.y)
    return np.clip(m.predict(te[FEATS]), 0, None), m

def prophet_one(args):
    sid, origin, df = args
    import logging as lg
    lg.getLogger('cmdstanpy').disabled = True
    tr = df[df.d < origin][['date', 'y']].rename(columns={'date': 'ds'})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False, seasonality_mode='additive')
    m.fit(tr)
    fut = pd.DataFrame({'ds': df[(df.d >= origin) & (df.d < origin + H)].date.values})
    return sid, origin, np.clip(m.predict(fut).yhat.values, 0, None)

out = long[long.d >= ORIGINS[0]][['sid', 'item_id', 'store_id', 'cat_id', 'd', 'y']].copy()
out = out[out.d < ORIGINS[-1] + H].reset_index(drop=True)

# XGBoost: 5 seeds
SEEDS = [0, 1, 2, 3, 4]
for sd in SEEDS:
    col = np.full(len(out), np.nan)
    for o in ORIGINS:
        p, m = xgb_fit_predict(o, sd)
        mask = ((out.d >= o) & (out.d < o + H)).values
        col[mask] = p
        if sd == 0 and o == ORIGINS[-1]:
            imp = dict(zip(FEATS, [float(x) for x in m.feature_importances_]))
    out[f'xgb_s{sd}'] = col
    print('xgb seed', sd, round(time.time() - t0, 1))

# Prophet per series and origin
tasks = []
for sid, df in long.groupby('sid'):
    for o in ORIGINS:
        tasks.append((sid, o, df[['d', 'date', 'y']]))
pro = {}
with ProcessPoolExecutor(2) as ex:
    for k, (sid, o, p) in enumerate(ex.map(prophet_one, tasks, chunksize=8)):
        pro[(sid, o)] = p
        if k % 150 == 0:
            print('prophet', k, len(tasks), round(time.time() - t0, 1), flush=True)
col = np.full(len(out), np.nan)
for (sid, o), p in pro.items():
    mask = ((out.sid == sid) & (out.d >= o) & (out.d < o + H)).values
    col[mask] = p
out['prophet'] = col

# baselines: seasonal naive (last 7 days repeated) and 28-day moving average, at each origin
hist = long.pivot(index='sid', columns='d', values='y')
sn = np.full(len(out), np.nan); ma = np.full(len(out), np.nan)
for o in ORIGINS:
    last7 = hist[[o - 7 + i for i in range(7)]]
    m28 = hist[[o - 28 + i for i in range(28)]].mean(axis=1)
    mask = ((out.d >= o) & (out.d < o + H)).values
    sub_o = out[mask]
    sn[mask] = [last7.loc[s, o - 7 + ((d - o) % 7)] for s, d in zip(sub_o.sid, sub_o.d)]
    ma[mask] = m28.loc[sub_o.sid].values
out['snaive'] = sn; out['ma28'] = ma
out.to_pickle(f'{R}/preds_raw.pkl')
json.dump({'feat_importance': imp, 'series': int(out.sid.nunique()), 'items': chosen,
           'eligible_items': int(len(eligible))}, open(f'{R}/e1_meta.json', 'w'), indent=1)
print('done', round(time.time() - t0, 1))
