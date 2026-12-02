"""Study F2: cell-sentinel feasibility check on your own phone logs (Termux JSONL).
Usage: python3 analyze_phone_logs.py PARKED.jsonl DRIVE1.jsonl [DRIVE2.jsonl ...] > results.json
Raw logs contain locations and are NOT part of this repository; only derived statistics are published."""
import json, sys, collections
import numpy as np

def load(f):
    out = []
    for l in open(f):
        try: r = json.loads(l)
        except ValueError: continue
        if isinstance(r.get('cells'), list): out.append(r)
    return out

def site(c):  # LTE eNodeB id = ci >> 8
    ci = c.get('ci')
    if c.get('type') == 'lte' and ci not in (None, 2147483647): return ('lte', c.get('mnc'), ci >> 8)

def cellkey(c): return (c.get('type'), c.get('mnc'), c.get('ci') or c.get('cid'), c.get('pci'))

def parked(R, learn_s=7200, win=180, n=2):
    t0 = R[0]['t']; first = {}
    for r in R:
        for c in R[0:0] or r['cells']:
            if c.get('registered'): first.setdefault(cellkey(c), r['t'] - t0)
    home = {k for k, f in first.items() if f < learn_s}
    seen = [(r['t'], cellkey(c)) for r in R if r['t'] - t0 >= learn_s for c in r['cells']
            if c.get('registered') and cellkey(c) not in home]
    alarms, last = 0, -1e9
    for t, _ in seen:
        if len({k for tt, k in seen if t - win <= tt <= t}) >= n and t - last > win: alarms += 1; last = t
    h = (R[-1]['t'] - t0 - learn_s) / 3600
    chg = sum(1 for a, b in zip(R, R[1:]) if {cellkey(c) for c in a['cells'] if c.get('registered')} != {cellkey(c) for c in b['cells'] if c.get('registered')})
    return dict(hours=round((R[-1]['t'] - t0) / 3600, 2), distinct_serving=len(first), home_set=len(home),
                alarms_after_learning=alarms, hours_after_learning=round(h, 2),
                serving_changes_per_h=round(chg / ((R[-1]['t'] - t0) / 3600), 1))

def drive_delay(drives, n_list=(1, 2, 3), win=180, prev=60):
    S = []
    for R in drives:
        t0 = R[0]['t']; S.append([(r['t'] - t0, {site(c) for c in r['cells'] if c.get('registered') and site(c)}) for r in R])
    out = {}
    for n in n_list:
        d = []
        for seq in S:
            T = seq[-1][0]
            for s, _ in seq:
                if s < prev or s > T - 120: continue
                home = set().union(*[k for t, k in seq if s - prev <= t <= s])
                ev = [(t, k) for t, ks in seq if t > s for k in ks if k not in home]
                x = np.inf
                for t, _ in ev:
                    if len({k for tt, k in ev if t - win <= tt <= t}) >= n: x = t - s; break
                d.append(x)
        a = np.array(d); f = np.isfinite(a)
        out[f'n={n}'] = dict(starts=len(a), detected_pct=round(100 * f.mean()), median_s=float(np.median(a[f])),
                             within_60=round(float((a <= 60).mean()), 2), within_120=round(float((a <= 120).mean()), 2))
    return out

if __name__ == '__main__':
    P = load(sys.argv[1]); D = [load(f) for f in sys.argv[2:]]
    print(json.dumps(dict(parked=parked(P), drives_theft_delay=drive_delay(D),
                          drive_serving_changes_per_h=[round(sum(1 for a, b in zip(R, R[1:]) if {cellkey(c) for c in a['cells'] if c.get('registered')} != {cellkey(c) for c in b['cells'] if c.get('registered')}) / ((R[-1]['t'] - R[0]['t']) / 3600), 1) for R in D]), indent=1))
