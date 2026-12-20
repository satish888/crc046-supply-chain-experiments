"""E5: single-node micro-benchmarks of the reference Python implementations."""
import json, time, heapq, bisect, numpy as np, pandas as pd, xgboost as xgb, platform, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
rng = np.random.default_rng(0)
res = {}

def timeit(fn, n):
    t = []
    for _ in range(n):
        a = time.perf_counter(); fn(); t.append(time.perf_counter() - a)
    t = np.array(t) * 1e3
    return dict(p50_ms=float(np.percentile(t, 50)), p95_ms=float(np.percentile(t, 95)), per_s=float(1e3 / np.mean(t)))

# ---- Algorithm 1: evaluate one reading against a 60-minute history (about 60 readings)
LO, HI = 0.0, 4.0
hist = {}
def alg1(asset, ts, x):
    h = hist.setdefault(asset, [])
    bisect.insort(h, (ts, x))
    cut = h[-1][0] - 3_600_000
    while h and h[0][0] < cut:
        h.pop(0)
    exp = unk = 0.0
    for (t0, x0), (t1, x1) in zip(h, h[1:]):
        dt = t1 - t0; o0 = x0 < LO or x0 > HI; o1 = x1 < LO or x1 > HI
        if dt > 300_000:
            unk += dt; exp += dt if (o0 or o1) else 0
        elif o0 and o1: exp += dt
        elif o0 or o1: exp += dt / 2
    return exp, unk
clock = [0]
def one_reading():
    clock[0] += 1_200
    alg1(int(rng.integers(0, 50)), clock[0] + int(rng.integers(-5000, 5000)), float(rng.normal(2.5, 1.5)))
for _ in range(20000): one_reading()       # warm up histories
res['alg1_eval_reading'] = timeit(one_reading, 20000)
res['alg1_mean_history_len'] = float(np.mean([len(h) for h in hist.values()]))

# ---- Algorithm 3: enqueue and assign with 10,000 queued tasks and a 200-robot registry
Q = []
for i in range(10000):
    heapq.heappush(Q, (-rng.random(), i, rng.uniform(1, 80)))
robots = [dict(cap=25.0 if k < 140 else 100.0, idle=True) for k in range(200)]
def assign():
    r = robots[int(rng.integers(0, 200))]
    skipped = []
    while Q:
        t = heapq.heappop(Q)
        if t[2] <= r['cap']:
            break
        skipped.append(t)
    for s in skipped: heapq.heappush(Q, s)
    heapq.heappush(Q, (-rng.random(), int(rng.integers(1e9)), rng.uniform(1, 80)))   # keep queue size constant
res['alg3_assign_10k_queue'] = timeit(assign, 20000)

# ---- Algorithm 4: map and validate one order line (lookups in in-memory reference tables)
item_master = {f'S{i}': dict(w=rng.uniform(0.1, 30)) for i in range(50000)}
slot_db = {('DC1', f'S{i}'): f'A{i%90:02d}-{i%40:02d}' for i in range(50000)}
def alg4():
    sku = f'S{int(rng.integers(0, 50000))}'
    o = dict(order_id='O1', line_id=1, sku_id=sku, quantity=int(rng.integers(1, 5)), fulfillment_node='DC1', promised_ship_ms=10**12)
    if any(o.get(k) is None for k in ('order_id', 'line_id', 'sku_id', 'quantity', 'fulfillment_node')) or o['quantity'] <= 0:
        return None
    loc = slot_db.get((o['fulfillment_node'], sku)); w = item_master[sku]['w']
    return dict(task_id=f"PICK-{o['order_id']}-{o['line_id']}", location=loc, weight_kg=w * o['quantity'],
                deadline_ms=o['promised_ship_ms'] - 45 * 60_000)
res['alg4_map_order_line'] = timeit(alg4, 50000)

# ---- Algorithm 2: XGBoost inference, single row and batch of 300 series x 28 days
X = rng.random((50000, 19)); y = rng.poisson(2, 50000)
m = xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, tree_method='hist', n_jobs=2).fit(X, y)
one = X[:1]; batch = X[:8400]
res['alg2_xgb_single_row'] = timeit(lambda: m.predict(one), 2000)
b = timeit(lambda: m.predict(batch), 50)
res['alg2_xgb_batch_8400_rows'] = dict(b, rows_per_s=float(8400 * b['per_s']))

res['hardware'] = dict(cpu=open('/proc/cpuinfo').read().split('model name')[1].split('\n')[0].strip(': ').strip(),
                       cores=os.cpu_count(), ram_gb=round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30, 1),
                       python=platform.python_version(), os=platform.platform())
import sklearn, prophet, scipy
res['versions'] = dict(numpy=np.__version__, pandas=pd.__version__, xgboost=xgb.__version__, scikit_learn=sklearn.__version__,
                       prophet=prophet.__version__, scipy=scipy.__version__)
json.dump(res, open(f'{R}/e5_bench.json', 'w'), indent=1)
for k, v in res.items(): print(k, v)
