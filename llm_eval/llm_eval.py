"""E5 (LLM): shadow-mode evaluation and calibration of Algorithm 5's confidence gate.

Generates labeled supply chain exception cases whose correct action follows from written policies,
runs Algorithm 5 (retrieval + k sampled LLM responses), fits the isotonic calibration map on the
earlier 70% of cases, and evaluates calibration and the auto-execution threshold on the later 30%.

Usage:
  pip install numpy scikit-learn
  export ANTHROPIC_API_KEY=...   (or OPENAI_API_KEY=...)
  python llm_eval.py --provider anthropic --model claude-haiku-5-5 --cases 600
  python llm_eval.py --provider openai --model gpt-4o-mini --cases 600
  python llm_eval.py --provider ollama --model qwen2.5:7b --cases 400 --workers 2   # free, local
  python llm_eval.py --provider mock      # pipeline test only; results are NOT reportable

Outputs: responses_<model>.jsonl (cache, resumable) and results_<model>.json
"""
import argparse, json, math, os, random, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression

ACTIONS = ['REORDER', 'EXPEDITE', 'TRANSFER', 'HOLD', 'NO_ACTION']
ALLOWED_AUTO = {'REORDER', 'TRANSFER', 'HOLD', 'NO_ACTION'}     # EXPEDITE incurs cost: always human review

DOCS = [
 ('POL-01', 'Cold chain policy. Quarantine (action HOLD) any lot whose cumulative temperature exposure exceeds 30 minutes for chilled products or 15 minutes for frozen products. If exposure is at or below the limit, take no action (NO_ACTION).'),
 ('POL-02', 'Replenishment policy for stockout risk. Compute days of cover as on-hand units divided by the daily demand forecast. If days of cover is less than the supplier lead time in days plus a 3-day buffer, place a replenishment order (REORDER). Otherwise take no action (NO_ACTION).'),
 ('POL-03', 'Supplier delay policy. When a supplier reports a delay, compute days of cover as on-hand units divided by the daily demand forecast and compare it with the lead time plus the reported delay in days. If days of cover is shorter and the regional distribution center holds at least 7 days of demand for the item, transfer stock from the distribution center (TRANSFER). If days of cover is shorter and the distribution center holds less than 7 days of demand, expedite with the supplier (EXPEDITE). If days of cover is not shorter, take no action (NO_ACTION).'),
 ('POL-04', 'Overstock policy. Compute days of cover as on-hand units divided by the daily demand forecast. If days of cover exceeds 60 days and another store in the region has less than 14 days of cover for the same item, transfer the excess (TRANSFER). Otherwise take no action (NO_ACTION).'),
 ('SLA-11', 'Supplier service level agreement. Standard lead time is stated per supplier in days. Expedited shipments cost 2.5 times the standard freight rate and must be approved by a category manager.'),
 ('INC-07', 'Incident report. A refrigerated trailer lost power for 40 minutes; chilled lots were quarantined and later released after quality testing.'),
 ('INC-12', 'Incident report. A port closure delayed inbound containers by 9 days; stores with low cover were served by transfers from the regional distribution center.'),
 ('SOP-05', 'Standard operating procedure. Transfers between stores require the receiving store to accept the shipment in the warehouse management system before dispatch.'),
]

def gen_cases(n, seed=11):
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        kind = ['cold_chain_breach', 'stockout_risk', 'supplier_delay', 'overstock'][i % 4]
        borderline = rng.random() < 0.35
        c = dict(case_id=i, issue_type=kind, sku_id=f'SKU{rng.randint(10000, 99999)}', location=f'Store {rng.randint(100, 999)}',
                 category=rng.choice(['dairy', 'produce', 'frozen foods', 'household', 'toys', 'pharmacy']))
        if kind == 'cold_chain_breach':
            c['product_class'] = rng.choice(['chilled', 'frozen'])
            lim = 30 if c['product_class'] == 'chilled' else 15
            c['exposure_min'] = round(lim * (rng.uniform(0.85, 1.15) if borderline else rng.uniform(0.2, 2.5)), 1)
            c['truth'] = 'HOLD' if c['exposure_min'] > lim else 'NO_ACTION'
        else:
            f = round(rng.uniform(4, 80), 1); c['daily_forecast'] = f
            L = rng.randint(2, 10); c['lead_time_days'] = L
            if kind == 'stockout_risk':
                target = L + 3
                cover = target * (rng.uniform(0.85, 1.15) if borderline else rng.uniform(0.2, 3.0))
                c['on_hand'] = int(round(cover * f))
                c['truth'] = 'REORDER' if c['on_hand'] / f < target else 'NO_ACTION'
            elif kind == 'supplier_delay':
                d = rng.randint(2, 14); c['delay_days'] = d
                target = L + d
                cover = target * (rng.uniform(0.85, 1.15) if borderline else rng.uniform(0.2, 2.5))
                c['on_hand'] = int(round(cover * f))
                c['dc_days_of_demand'] = round(rng.uniform(5, 9) if borderline else rng.uniform(0, 30), 1)
                short = c['on_hand'] / f < target
                c['truth'] = ('TRANSFER' if c['dc_days_of_demand'] >= 7 else 'EXPEDITE') if short else 'NO_ACTION'
            else:
                cover = 60 * (rng.uniform(0.85, 1.15) if borderline else rng.uniform(0.3, 2.5))
                c['on_hand'] = int(round(cover * f))
                c['other_store_cover_days'] = round(rng.uniform(10, 18) if borderline else rng.uniform(2, 40), 1)
                c['truth'] = 'TRANSFER' if (c['on_hand'] / f > 60 and c['other_store_cover_days'] < 14) else 'NO_ACTION'
        c['borderline'] = borderline
        cases.append(c)
    return cases

_vec = TfidfVectorizer().fit([d[1] for d in DOCS]); _M = _vec.transform([d[1] for d in DOCS])
def retrieve(c, k=4):
    q = f"{c['category']} {c['issue_type'].replace('_', ' ')} supply chain {c['location']}"
    s = (_M @ _vec.transform([q]).T).toarray().ravel()
    return [DOCS[j] for j in np.argsort(-s)[:k]]

def prompt(c, docs):
    fields = {k: v for k, v in c.items() if k not in ('truth', 'borderline', 'case_id')}
    ctx = '\n'.join(f'[{i}] {t}' for i, t in docs)
    return ('You are a supply chain decision assistant. Decide the single correct action for the situation, '
            'following the retrieved policies exactly.\n\nCURRENT SITUATION (JSON):\n' + json.dumps(fields) +
            '\n\nOPERATIONAL CONTEXT (retrieved documents):\n' + ctx +
            '\n\nAllowed actions: ' + ', '.join(ACTIONS) + '.\nRespond ONLY with a JSON object with the fields: '
            '"action" (one of the allowed actions), "rationale" (one or two sentences), "risk_if_ignored" (one sentence), '
            '"cited_doc_ids" (list of document IDs you relied on), and "self_confidence" (your confidence from 0 to 1 that the action is correct).')

BASE_URL = None
NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def call_llm(provider, model, text, temperature):
    if provider == 'mock':          # pipeline test only
        return None
    for attempt in range(6):
        try:
            if provider == 'anthropic':
                req = urllib.request.Request('https://api.anthropic.com/v1/messages', method='POST',
                    headers={'x-api-key': os.environ['ANTHROPIC_API_KEY'], 'anthropic-version': '2023-06-01', 'content-type': 'application/json'},
                    data=json.dumps(dict(model=model, max_tokens=400, temperature=temperature, messages=[{'role': 'user', 'content': text}])).encode())
                r = json.load(urllib.request.urlopen(req, timeout=60)); return r['content'][0]['text']
            else:
                base = BASE_URL or ('http://localhost:11434/v1' if provider == 'ollama' else 'https://api.openai.com/v1')
                key = os.environ.get('OPENAI_API_KEY', 'ollama')
                body = dict(model=model, max_tokens=400, temperature=temperature, messages=[{'role': 'user', 'content': text}])
                if provider == 'ollama':
                    body['response_format'] = {'type': 'json_object'}
                req = urllib.request.Request(base.rstrip('/') + '/chat/completions', method='POST',
                    headers={'Authorization': 'Bearer ' + key, 'content-type': 'application/json'}, data=json.dumps(body).encode())
                op = NO_PROXY_OPENER if provider == 'ollama' else urllib.request.build_opener()
                r = json.load(op.open(req, timeout=180)); return r['choices'][0]['message']['content']
        except Exception as e:
            if attempt == 0: print('call error:', repr(e)[:200], flush=True)
            time.sleep(2 ** attempt)
    return None

def parse(raw):
    if raw is None: return None
    m = re.search(r'\{.*\}', raw, re.S)
    if not m: return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    if d.get('action') not in ACTIONS: return None
    return d

def mock_response(c, rng):
    a = c['truth'] if rng.random() < (0.7 if c['borderline'] else 0.95) else rng.choice(ACTIONS)
    return json.dumps(dict(action=a, rationale='mock', risk_if_ignored='mock', cited_doc_ids=['POL-02'], self_confidence=0.9))

def wilson_lower(k, n, z=1.96):
    if n == 0: return 0.0
    p = k / n; d = 1 + z * z / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d

def ece(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y); e = 0.0
    for b in range(bins):
        m = (p >= b / bins) & (p < (b + 1) / bins if b < bins - 1 else p <= 1)
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--provider', choices=['anthropic', 'openai', 'ollama', 'mock'], required=True)
    ap.add_argument('--base-url', default=None, help='OpenAI-compatible endpoint (default for ollama: http://localhost:11434/v1)')
    ap.add_argument('--model', default='mock'); ap.add_argument('--cases', type=int, default=400)
    ap.add_argument('--k', type=int, default=5); ap.add_argument('--temperature', type=float, default=0.7)
    ap.add_argument('--target', type=float, default=0.95); ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    global BASE_URL
    BASE_URL = a.base_url
    cases = gen_cases(a.cases)
    safe = re.sub(r'[^A-Za-z0-9._-]', '_', a.model)
    cache_f = f'responses_{safe}.jsonl'
    cache = {}
    if os.path.exists(cache_f):
        for line in open(cache_f):
            r = json.loads(line); cache[(r['case_id'], r['j'])] = r['raw']
    todo = [(c, j) for c in cases for j in range(a.k) if (c['case_id'], j) not in cache]
    rng = random.Random(5)
    def work(cj):
        c, j = cj
        raw = mock_response(c, rng) if a.provider == 'mock' else call_llm(a.provider, a.model, prompt(c, retrieve(c)), a.temperature)
        return c['case_id'], j, raw
    t0 = time.time()
    with open(cache_f, 'a') as fo, ThreadPoolExecutor(a.workers) as ex:
        for n, (cid, j, raw) in enumerate(ex.map(work, todo)):
            cache[(cid, j)] = raw; fo.write(json.dumps(dict(case_id=cid, j=j, raw=raw)) + '\n')
            if n % 50 == 0: print(f'{n}/{len(todo)} calls, {time.time() - t0:.0f} s elapsed', flush=True)
    rows = []
    for c in cases:
        docs = {d[0] for d in retrieve(c)}
        R = [parse(cache.get((c['case_id'], j))) for j in range(a.k)]
        V = [r for r in R if r]
        if V:
            acts = [r['action'] for r in V]; top = max(set(acts), key=acts.count)
            agree = acts.count(top) / a.k
            cited = np.mean([bool(set(r.get('cited_doc_ids') or []) & docs) for r in V])
            selfc = float(np.mean([min(1, max(0, float(r.get('self_confidence', 0) or 0))) for r in V if r.get('action') == top]))
        else:
            top, agree, cited, selfc = None, 0.0, 0.0, 0.0
        rows.append(dict(case_id=c['case_id'], issue=c['issue_type'], borderline=c['borderline'], truth=c['truth'], action=top,
                         correct=int(top == c['truth']), agree=agree, valid=len(V) / a.k, cited=float(cited), self_conf=selfc))
    rows.sort(key=lambda r: r['case_id'])
    n_fit = int(0.7 * len(rows)); fit, test = rows[:n_fit], rows[n_fit:]
    score = lambda r: r['agree'] * r['valid'] * (0.5 + 0.5 * r['cited'])
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit([score(r) for r in fit], [r['correct'] for r in fit])
    for r in rows: r['p_cal'] = float(iso.predict([score(r)])[0])
    y = [r['correct'] for r in test]
    res = dict(model=a.model, provider=a.provider, cases=len(rows), k=a.k, temperature=a.temperature,
               mock=(a.provider == 'mock'), fit_cases=len(fit), test_cases=len(test),
               accuracy_all=float(np.mean([r['correct'] for r in rows])),
               accuracy_test=float(np.mean(y)),
               accuracy_by_issue={i: float(np.mean([r['correct'] for r in rows if r['issue'] == i])) for i in sorted({r['issue'] for r in rows})},
               accuracy_borderline=float(np.mean([r['correct'] for r in rows if r['borderline']])),
               accuracy_clear=float(np.mean([r['correct'] for r in rows if not r['borderline']])),
               ece_self_reported_test=ece([r['self_conf'] for r in test], y),
               ece_calibrated_test=ece([r['p_cal'] for r in test], y),
               mean_self_conf_test=float(np.mean([r['self_conf'] for r in test])))
    table = []
    for th in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99]:
        sel = [r for r in test if r['p_cal'] >= th and r['action'] in ALLOWED_AUTO]
        k = sum(r['correct'] for r in sel)
        table.append(dict(threshold=th, coverage=len(sel) / len(test), n=len(sel), precision=(k / len(sel)) if sel else None,
                          wilson_lower=wilson_lower(k, len(sel))))
    res['threshold_table_test'] = table
    ok = [t for t in table if t['n'] >= 30 and t['wilson_lower'] >= a.target]
    res['chosen_threshold'] = ok[0]['threshold'] if ok else None
    res['target_precision'] = a.target
    json.dump(dict(summary=res, rows=rows), open(f'results_{safe}.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == '__main__':
    main()
