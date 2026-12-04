#!/usr/bin/env python3
"""Train the Undervisited Radar forecaster.

Fits a ridge regression that predicts, for every eligible game in a
snapshot (visits < 25,000), log1p of the visits it will gain over the
next 30 days. The training data is the kit's 12 practice snapshots:
examples/input/pNN.in holds the snapshot and examples/reference/pNN.out
holds every game's visit total after 30 days (`outcomes`), so the gain
of a game is outcomes[id] - visits.

Model selection is by leave-one-week-out cross-validation scored with
the competition's own DCG-like formula, over: the feature set, the
ridge lambda, the "cover" filter threshold (predicted gain / visits
still needed), the ranking key used to order the filtered games, a
drift-dependent cap on the number of picks, and the platform drift
gate below which the answer is an empty list. The final model is refit
on all 12 weeks with the winning configuration and printed as
TypeScript constants for main.ts.

Python 3 standard library only.
"""

import json
import math
import os
import sys

KIT = os.path.expanduser(
    "~/workspace/makefun/undervisited-kit/"
    "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit"
)
WEEKS = ["p%02d" % i for i in range(1, 13)]
ELIGIBLE_BELOW = 25000
TARGET_VISITS = 100000


# ---------------------------------------------------------------- data

def load_week(name):
    with open(os.path.join(KIT, "examples", "input", name + ".in")) as fh:
        snap = json.load(fh)
    with open(os.path.join(KIT, "examples", "reference", name + ".out")) as fh:
        ref = json.load(fh)
    return snap["games"], ref


def snapshot_drift(games):
    """Platform-wide recent momentum: total visits in the last 3 days of
    the window divided by the total in the first 3 days, over all games."""
    recent = 0.0
    early = 0.0
    for g in games:
        d = g["daily_visits"]
        recent += sum(d[-3:])
        early += sum(d[:3])
    if early <= 0:
        return 1.0
    return recent / early


# ------------------------------------------------------------ features

def game_features(g, drift, extra):
    """Per-game feature vector. main.ts implements this identically.
    The first 14 features are the base set; `extra` appends two more."""
    d = g["daily_visits"]
    n = len(d)
    visits = g["visits"]
    last3 = d[-3:]
    last7 = d[-7:]
    first3 = d[:3]

    def mean(xs):
        return sum(xs) / len(xs)

    # Least-squares line of log1p(daily) against the day index.
    ys = [math.log1p(x) for x in d]
    mx = (n - 1) / 2.0
    my = mean(ys)
    sxx = sum((i - mx) ** 2 for i in range(n))
    sxy = sum((i - mx) * (ys[i] - my) for i in range(n))
    slope = sxy / sxx if sxx > 0 else 0.0
    intercept = my - slope * mx
    resid_var = sum((ys[i] - (intercept + slope * i)) ** 2 for i in range(n)) / n
    resid_std = math.sqrt(resid_var)

    lifetime_rate = visits / max(g["days_since_release"], 1)
    window_total = sum(d)

    feats = [
        math.log1p(mean(last3)),                    # 0 recent level (3d)
        math.log1p(mean(last7)),                    # 1 recent level (7d)
        math.log1p(mean(d)),                        # 2 window level
        math.log1p(d[-1]),                          # 3 last day level
        slope,                                      # 4 log-linear growth slope
        resid_std,                                  # 5 volatility around the trend
        g["favorites"] / max(visits, 1),            # 6 favorites share
        float(g["avg_session_min"]),                # 7 session length
        math.log1p(g["days_since_release"]),        # 8 age
        mean(last3) / (lifetime_rate + 1.0),        # 9 acceleration vs lifetime
        math.log1p(visits),                         # 10 current scale
        sum(last3) / max(window_total, 1),          # 11 share of window in last 3d
        drift,                                      # 12 platform drift
        slope * n,                                  # 13 growth over the whole window
    ]
    if extra:
        feats.append(math.log1p(max(d)))            # 14 single-day peak level
        feats.append(math.log((sum(last3) + 3.0)
                              / (sum(first3) + 3.0)))  # 15 own momentum ratio
    return feats


# -------------------------------------------------------------- model

def solve_linear(a, b):
    """Gaussian elimination with partial pivoting; solves a x = b."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            continue
        m[col], m[piv] = m[piv], m[col]
        pv = m[col][col]
        for r in range(n):
            if r != col and m[r][col] != 0.0:
                factor = m[r][col] / pv
                for c in range(col, n + 1):
                    m[r][c] -= factor * m[col][c]
    return [m[i][n] / m[i][i] if abs(m[i][i]) >= 1e-12 else 0.0 for i in range(n)]


class Ridge:
    def __init__(self, mu, sd, weights, bias):
        self.mu = mu
        self.sd = sd
        self.weights = weights
        self.bias = bias

    def predict(self, feats):
        total = self.bias
        for j, w in enumerate(self.weights):
            total += w * (feats[j] - self.mu[j]) / self.sd[j]
        return total


def fit_ridge(rows, lam):
    """rows: list of (features, target). Features are standardized;
    the bias is the target mean and is not penalized."""
    n_feat = len(rows[0][0])
    n = len(rows)
    mu = [sum(r[0][j] for r in rows) / n for j in range(n_feat)]
    sd = []
    for j in range(n_feat):
        var = sum((r[0][j] - mu[j]) ** 2 for r in rows) / n
        s = math.sqrt(var)
        sd.append(s if s > 1e-9 else 1.0)
    y_mean = sum(r[1] for r in rows) / n
    a = [[0.0] * n_feat for _ in range(n_feat)]
    b = [0.0] * n_feat
    for feats, y in rows:
        z = [(feats[j] - mu[j]) / sd[j] for j in range(n_feat)]
        yc = y - y_mean
        for j in range(n_feat):
            b[j] += z[j] * yc
            zj = z[j]
            aj = a[j]
            for k in range(n_feat):
                aj[k] += zj * z[k]
    for j in range(n_feat):
        a[j][j] += lam
    weights = solve_linear(a, b)
    return Ridge(mu, sd, weights, y_mean)


# ------------------------------------------------------------- scoring

def dcg_score(picks, breakouts):
    """The competition's score, as written in RULES.txt."""
    if not breakouts:
        return 1.0 if not picks else 0.0
    tset = set(breakouts)
    num = 0.0
    for i, pid in enumerate(picks, start=1):
        if pid in tset:
            num += 1.0 / math.log2(i + 1)
    denom_len = max(len(picks), min(len(breakouts), 10))
    den = sum(1.0 / math.log2(i + 1) for i in range(1, denom_len + 1))
    return num / den if den > 0 else 0.0


def rank_key(kind, gain, visits):
    need = TARGET_VISITS - visits
    if kind == "cover":
        return gain / need if need > 0 else 0.0
    if kind == "gain":
        return gain
    if kind == "surplus":
        return gain - need
    if kind == "sqrtcover":
        return gain / math.sqrt(need) if need > 0 else 0.0
    raise ValueError(kind)


def pick_cap(kind, drift):
    if kind == "none":
        return 10
    if kind == "drift":
        if drift < 1.20:
            return 4
        if drift < 1.60:
            return 7
        return 10
    raise ValueError(kind)


def evaluate(preds, week, cover_thr, gate_thr, kind, cap_kind):
    """preds: list of (id, visits, predicted gain) for eligible games."""
    if gate_thr is not None and week["drift"] < gate_thr:
        return 0.0 if week["breakouts"] else 1.0, []
    kept = []
    for gid, visits, gain in preds:
        need = TARGET_VISITS - visits
        cover = gain / need if need > 0 else 0.0
        if cover >= cover_thr:
            kept.append((rank_key(kind, gain, visits), gid))
    kept.sort(key=lambda t: (-t[0], t[1]))
    cap = pick_cap(cap_kind, week["drift"])
    picks = [gid for _, gid in kept[:cap]]
    return dcg_score(picks, week["breakouts"]), picks


# ---------------------------------------------------------------- main

def prepare(extra):
    weeks = {}
    for name in WEEKS:
        games, ref = load_week(name)
        drift = snapshot_drift(games)
        outcomes = ref["outcomes"]
        eligible = []
        rows = []
        for g in games:
            if g["visits"] >= ELIGIBLE_BELOW:
                continue
            feats = game_features(g, drift, extra)
            eligible.append((g["id"], g["visits"], feats))
            gain = outcomes[g["id"]] - g["visits"]
            rows.append((feats, math.log1p(max(gain, 0))))
        weeks[name] = {
            "n_games": len(games),
            "drift": drift,
            "breakouts": ref["breakouts"],
            "eligible": eligible,
            "rows": rows,
        }
    return weeks


def main():
    lambdas = [3.0, 10.0, 30.0, 100.0]
    thresholds = [0.30, 0.40, 0.50, 0.65]
    gates = [None, 1.06, 1.10]
    kinds = ["cover", "gain", "surplus", "sqrtcover"]
    caps = ["none", "drift"]

    best = None
    for extra in (False, True):
        weeks = prepare(extra)
        # Predictions depend only on (extra, lambda, held week): fit once
        # per combination, then score every selection rule from them.
        cv_preds = {}
        for lam in lambdas:
            for held in WEEKS:
                rows = []
                for name in WEEKS:
                    if name != held:
                        rows.extend(weeks[name]["rows"])
                model = fit_ridge(rows, lam)
                cv_preds[(lam, held)] = [
                    (gid, visits, math.expm1(model.predict(feats)))
                    for gid, visits, feats in weeks[held]["eligible"]
                ]
        for lam in lambdas:
            for thr in thresholds:
                for gate in gates:
                    for kind in kinds:
                        for cap in caps:
                            total = 0.0
                            passes = 0
                            for held in WEEKS:
                                s, _ = evaluate(cv_preds[(lam, held)],
                                                weeks[held], thr, gate,
                                                kind, cap)
                                total += s
                                if s >= 0.4:
                                    passes += 1
                            cand = (total, passes, extra, lam, thr, gate,
                                    kind, cap)
                            if best is None or cand[:2] > best[:2]:
                                best = cand
        total, passes, x, lam, thr, gate, kind, cap = best
        print("feature set extra=%s: best so far total %.3f passes %d "
              "(lambda %g thr %g gate %s key %s cap %s)"
              % (extra, total, passes, lam, thr, gate, kind, cap))

    total, passes, extra, lam, thr, gate, kind, cap = best
    print("\nchosen: extra=%s lambda=%g cover_thr=%g gate=%s rank_key=%s cap=%s"
          % (extra, lam, thr, gate, kind, cap))
    print("LOOCV total %.3f over 12 weeks, %d passes @0.4" % (total, passes))

    weeks = prepare(extra)
    print("\nLOOCV per-week scores with the chosen configuration:")
    for held in WEEKS:
        rows = []
        for name in WEEKS:
            if name != held:
                rows.extend(weeks[name]["rows"])
        model = fit_ridge(rows, lam)
        preds = [(gid, visits, math.expm1(model.predict(feats)))
                 for gid, visits, feats in weeks[held]["eligible"]]
        s, picks = evaluate(preds, weeks[held], thr, gate, kind, cap)
        print("  %s: score %.3f  picks %d  breakouts %d"
              % (held, s, len(picks), len(weeks[held]["breakouts"])))

    all_rows = []
    for name in WEEKS:
        all_rows.extend(weeks[name]["rows"])
    final = fit_ridge(all_rows, lam)
    print("\nfinal model refit on all 12 weeks.")
    print("in-sample per-week scores:")
    for name in WEEKS:
        preds = [(gid, visits, math.expm1(final.predict(feats)))
                 for gid, visits, feats in weeks[name]["eligible"]]
        s, picks = evaluate(preds, weeks[name], thr, gate, kind, cap)
        print("  %s: score %.3f  picks %d" % (name, s, len(picks)))

    def fmt(xs):
        return "[" + ", ".join("%.10g" % x for x in xs) + "]"

    print("\n--- TypeScript constants for main.ts ---")
    print("const EXTRA_FEATURES = %s;" % ("true" if extra else "false"))
    print("const MU = %s;" % fmt(final.mu))
    print("const SD = %s;" % fmt(final.sd))
    print("const W = %s;" % fmt(final.weights))
    print("const BIAS = %.10g;" % final.bias)
    print("const COVER_THR = %g;" % thr)
    print("const GATE_THR = %s;" % ("null" if gate is None else "%g" % gate))
    print("const RANK_KEY = %r;" % kind)
    print("const PICK_CAP = %r;" % cap)


if __name__ == "__main__":
    sys.exit(main())
