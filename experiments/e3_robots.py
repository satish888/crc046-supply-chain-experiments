import os
"""E3: Discrete-event simulation of multi-robot task allocation (Algorithm 3 vs baselines)."""
import json, heapq, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
SHIFT = 8 * 3600
N_LIGHT, N_HEAVY = 20, 10
CAP = {'light': 25.0, 'heavy': 100.0}
MIN_BATTERY = 20
import os
SVC_LO, SVC_HI = float(os.environ.get('SVC_LO', 90)), float(os.environ.get('SVC_HI', 300))
SVC_MEAN = (SVC_LO + SVC_HI) / 2 + 30
NOISE = float(os.environ.get('NOISE', 0.15))
HEAVY = float(os.environ.get('HEAVY', 0.25))
SCEN = os.environ.get('SCEN', 'all')
TAG = os.environ.get('TAG', '')

def gen_tasks(rng, rho):
    # mean service ~ travel U(90,300) + pick 30 => 225 s; fleet of 30 => capacity 30/225 tasks per s.
    # Arrival rate is rho x capacity, except a two-hour order surge (hours 3 to 5) at SURGE x capacity.
    cap = (N_LIGHT + N_HEAVY) / SVC_MEAN
    lam_max = max(rho, SURGE) * cap
    t, tasks = 0.0, []
    while True:
        t += rng.exponential(1 / lam_max)            # thinning for a time-varying Poisson process
        if t > SHIFT:
            break
        lam_t = (SURGE if 3 * 3600 <= t < 5 * 3600 else rho) * cap
        if rng.random() > lam_t / lam_max:
            continue
        heavy = rng.random() < HEAVY
        w = rng.uniform(25, 80) if heavy else min(24.9, rng.lognormal(np.log(8), 0.5))
        impact = rng.beta(2, 5)                                   # true P(stockout | 30 min delay)
        pred = float(np.clip(impact + rng.normal(0, NOISE), 0, 1))  # ML estimate with error
        tasks.append(dict(arr=t, w=w, dl=t + rng.uniform(30, 90) * 60, impact=impact, pred=pred,
                          svc=rng.uniform(SVC_LO, SVC_HI) + 30))
    return tasks

def simulate(tasks, policy, rng):
    robots = [dict(kind='light', busy_until=0.0, batt=rng.uniform(60, 100)) for _ in range(N_LIGHT)] + \
             [dict(kind='heavy', busy_until=0.0, batt=rng.uniform(60, 100)) for _ in range(N_HEAVY)]
    queue = []            # list of task indices waiting
    events = [(tk['arr'], 0, i) for i, tk in enumerate(tasks)]   # (time, type 0=arrival 1=robot free, id)
    for r in range(len(robots)):
        events.append((0.0, 1, r))
    heapq.heapify(events)
    done = {}
    idle = set()
    busy_time = 0.0

    def score(i, now):
        tk = tasks[i]
        if policy == 'fifo' or policy == 'fifo_block':
            return tk['arr']
        if policy == 'edf':
            return tk['dl']
        urg = min(1.0, max(0.0, 1 - (tk['dl'] - now) / 3600.0))
        return -(0.5 * urg + 0.5 * tk['pred'])

    def try_assign(r, now):
        nonlocal busy_time
        rb = robots[r]
        if rb['batt'] < MIN_BATTERY:          # charge for 20 minutes
            rb['batt'] = 100.0
            heapq.heappush(events, (now + 1200, 1, r)); return True
        if not queue:
            return False
        order = sorted(queue, key=lambda i: score(i, now))
        if policy == 'fifo_block':
            cand = [order[0]] if tasks[order[0]]['w'] <= CAP[rb['kind']] else []
        else:
            cand = [i for i in order if tasks[i]['w'] <= CAP[rb['kind']]][:1]
        if not cand:
            return False
        i = cand[0]; queue.remove(i)
        fin = now + tasks[i]['svc']
        done[i] = fin; busy_time += tasks[i]['svc']
        rb['batt'] -= tasks[i]['svc'] / 3600 * 12   # ~12% per busy hour
        heapq.heappush(events, (fin, 1, r))
        return True

    while events:
        now, typ, idx = heapq.heappop(events)
        if now > SHIFT + 4 * 3600:
            break
        if typ == 0:
            queue.append(idx)
            for r in list(idle):
                if try_assign(r, now):
                    idle.discard(r)
                    break
        else:
            if not try_assign(idx, now):
                idle.add(idx)
    n = len(tasks)
    comp_in_shift = [i for i, f in done.items() if f <= SHIFT]
    late = [i for i in range(n) if (i not in done) or done[i] > tasks[i]['dl']]
    imp_total = sum(t['impact'] for t in tasks)
    return dict(throughput_per_h=len(comp_in_shift) / 8.0,
                on_time=100 * (1 - len(late) / n),
                impact_weighted_late=100 * sum(tasks[i]['impact'] for i in late) / imp_total,
                utilization=100 * min(1.0, busy_time / ((N_LIGHT + N_HEAVY) * SHIFT)),
                n_tasks=n)

res = {}
for rho, SURGE in ([(0.75, 1.3), (0.85, 1.3), (0.9, 1.6)] if SCEN == 'all' else [(0.9, 1.6)]):
    for policy in ['fifo_block', 'fifo', 'edf', 'alg3']:
        runs = []
        for seed in range(10):
            rng = np.random.default_rng(seed)
            tasks = gen_tasks(rng, rho)
            runs.append(simulate(tasks, policy, np.random.default_rng(1000 + seed)))
        res[f'{rho}_{SURGE}_{policy}'] = {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs], ddof=1))] for k in runs[0]}
        print(rho, SURGE, policy, {k: [round(x, 2) for x in v] for k, v in res[f'{rho}_{SURGE}_{policy}'].items()}, flush=True)
json.dump(res, open(f'{R}/e3_robots{TAG}.json', 'w'), indent=1)
