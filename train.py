#!/usr/bin/env python3
"""Fit the ridge model whose weights are embedded in main.ts.

Usage: python3 train.py <kit examples dir>
  e.g. python3 train.py path/to/kit/examples   (the dir holding input/ and reference/)

Reads the 12 practice snapshots and their outcomes, computes the same 20 features
main.ts computes, fits a ridge regression (lambda=30, standardized features) on the
eligible games (visits < 25,000) with target log1p(visits gained in the 30 days after
the snapshot), and prints the weights/bias/means/stds to paste into main.ts.

Policy constants were chosen by leave-one-week-out cross-validation on the practice
snapshots with the contest's own scoring formula: cover threshold 0.5, at most 10
picks, and an empty answer when the platform drift (last-3-days / first-3-days total
visits) is under 1.07. LOOCV contest-score total: 7.47 of 12.
"""
import json, math, sys
import numpy as np

def mean(x):
    return sum(x) / len(x) if x else 0.0

def feats(g, drift):
    d = g['daily_visits']; n = len(d)
    xs = []; ys = []
    for i, v in enumerate(d):
        if v > 0:
            xs.append(i); ys.append(math.log(v))
    slope = 0.0; resid = 0.0
    if len(xs) >= 3:
        mx = mean(xs); my = mean(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den > 0:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
            resid = math.sqrt(mean([(y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys)]))
    last3 = mean(d[-3:]); last7 = mean(d[-7:]); first7 = mean(d[:7])
    prev3 = mean(d[-6:-3]) if n >= 6 else mean(d[:3])
    fav = g['favorites'] / max(1, g['visits'])
    age = g['days_since_release']
    life_rate = g['visits'] / max(1, age)
    peak_pos = d.index(max(d)) if d else 0
    return np.array([
        math.log1p(d[-1]), math.log1p(last3), math.log1p(last7), slope,
        math.log1p((last3 + 1) / (prev3 + 1)), math.log1p((last3 + 1) / (mean(d[:3]) + 1)),
        math.log1p(g['visits']), fav * 100, g['avg_session_min'], math.log1p(age),
        drift, math.log1p(max(d)), slope * math.log1p(last3),
        math.log1p(last3 / max(1.0, life_rate)), resid, (n - 1 - peak_pos) / max(1, n),
        math.log1p(last7 / max(1.0, first7)), d[-1] / max(1.0, last3),
        slope * 10, fav * g['avg_session_min'],
    ])

def main():
    ex = sys.argv[1] if len(sys.argv) > 1 else 'examples'
    X = []; Y = []
    for i in range(1, 13):
        snap = json.load(open(f'{ex}/input/p{i:02d}.in'))
        ref = json.load(open(f'{ex}/reference/p{i:02d}.out'))
        out = ref['outcomes']
        tot = [sum(g['daily_visits'][j] for g in snap['games']) for j in range(14)]
        drift = mean(tot[-3:]) / max(1, mean(tot[:3]))
        for g in snap['games']:
            if g['visits'] >= 25000:
                continue
            X.append(feats(g, drift))
            Y.append(math.log1p(max(0, out[g['id']] - g['visits'])))
    X = np.array(X); Y = np.array(Y)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    Z1 = np.hstack([Z, np.ones((len(Z), 1))])
    l2 = 30.0
    A = Z1.T @ Z1 + l2 * np.eye(Z1.shape[1]); A[-1, -1] -= l2
    w = np.linalg.solve(A, Z1.T @ Y)
    print('n_train =', len(X))
    print('WEIGHTS =', [float(x) for x in w[:-1]])
    print('BIAS =', float(w[-1]))
    print('MU =', [float(x) for x in mu])
    print('SD =', [float(x) for x in sd])

if __name__ == '__main__':
    main()
