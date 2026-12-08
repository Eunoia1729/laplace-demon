"""Retrain EunoiaLab's GBDT policy on fresh rounds, on the VM (numpy only: demon.gbm). Hourly timer
demon-gbdt-train.

    .venv/bin/python scripts/gbdt_retrain.py --lab lab --also data:eunoiabot --extra lab/rl/hist.npz \
        --out lab/gbdt_policy.json

Rows are the "rl" decision rows EunoiaLab logs at every batch (features, then the round's outcome), from
the last --hours, plus any --also account's rl rows and the newest rows of --extra (an rl_build set). Each
row is weighted 0.5 ** (age / --half-life hours), so the newest rounds count most. Rounds are ordered by
time: trees fit on the oldest 70%, the isotonic map on the next 15%, and the newest 15% compares the new
policy with the current one (expected-value policy scored on the outcomes, linear premium). Only if the new
one does at least as well is it refitted (trees on the oldest 85%, isotonic on the newest 15%) and written.

With --costs the policy also carries GBDT cost models (fill share and price over the quote, demon.rl
cost_features) refitted every run on the same accounts' real rl fills, weighted the same way; they are
replaced whatever happens to the win model, so the policy always prices buys from its latest fills.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from demon import gbm, rl  # noqa: E402
from fills_build import account  # noqa: E402
from learn_policy import lines_since  # noqa: E402
from rl_train import fit_premium, lab_rows  # noqa: E402


def log(*a):
    print(*a, flush=True)


def journal(unit, hours):
    return subprocess.run(["journalctl", "-u", unit, "-o", "short-unix", "--since", f"-{int(hours) + 1}h",
                           "--no-pager", "-g", "landed"], capture_output=True, text=True).stdout


def model(X, won, w, cal_X, cal_won, cal_w, prem, margin, trees):
    tr = gbm.fit(np.vstack([X, rl.mirror(X)]), np.concatenate([won, 1 - won]), np.concatenate([w, w]),
                 trees=trees)
    pol = rl.GBDTPolicy({"trees": tr, "iso_x": [0, 1], "iso_y": [0, 1], "premium": prem.to_dict(),
                         "margin": margin})
    ix, iy = gbm.isotonic(pol.p_left(cal_X), cal_won, cal_w)
    pol.iso_x, pol.iso_y = ix, iy
    return pol, {"trees": tr, "iso_x": ix.tolist(), "iso_y": iy.tolist(), "premium": prem.to_dict(),
                 "margin": margin}


def cost_trees(specs, hours, half_life, lab_flag, trees=150):
    """Fit the fill-share and price-over-quote models on [(data_dir, landed journal text, lab flag)]."""
    since = time.time() - hours * 3600
    rows = []
    for d, jtext, lab in specs:
        rows += account(lines_since(f"{d}/live/decisions.jsonl", since), lines_since(f"{d}/live/buys.jsonl", since),
                        jtext.splitlines(), lab)
    if len(rows) < 500:
        return None
    A = np.array(rows)
    k = len(rl.COST_FEATURES)
    F, t, filled, paid = A[:, :k], A[:, k], A[:, k + 2], A[:, k + 3]
    w = 0.5 ** ((t.max() - t) / 3600 / half_life)
    n, cost = F[:, 10], F[:, 2]
    kw = dict(trees=trees, depth=4, min_leaf=200, lr=0.06, loss="l2")
    fill = gbm.fit(F, filled / n, w, **kw)
    h = filled > 0
    prem = gbm.fit(F[h], paid[h] / filled[h] - cost[h], (w * filled)[h], **kw)
    over = paid[h] / filled[h] - cost[h]
    log(f"cost trees on {len(F)} placed decisions ({int(n.sum())} shares); mean price over quote "
        f"{np.average(over, weights=filled[h]):+.4f}, fill share {filled.sum() / n.sum():.3f}")
    return {"fill_trees": fill, "prem_trees": prem, "lab": lab_flag}


def win_only(d):
    """The policy without its cost trees: win models are compared on the linear premium (fast, and the same
    yardstick for both)."""
    return rl.GBDTPolicy({k: v for k, v in d.items() if k not in ("fill_trees", "prem_trees")})


def value(pol, X, won, rnd, prem):
    R = rl.returns(X, won, prem)
    a = pol.probs(X).argmax(1)
    _, inv = np.unique(rnd, return_inverse=True)
    pr = np.bincount(inv, weights=R[np.arange(len(a)), a])
    return pr.mean(), pr.std(ddof=1) / np.sqrt(len(pr))


def logloss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def write(path, d):
    tmp = Path(path + ".tmp")
    tmp.write_text(json.dumps(d))
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", required=True)
    ap.add_argument("--also", action="append", default=[], help="data_dir:journal_unit of another account")
    ap.add_argument("--extra", help="an rl_build set (older rounds), newest --extra-rows used")
    ap.add_argument("--extra-rows", type=int, default=100000)
    ap.add_argument("--hours", type=float, default=72)
    ap.add_argument("--half-life", type=float, default=24.0)
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--min-rounds", type=int, default=300)
    ap.add_argument("--costs", action="store_true", help="also refit GBDT cost models on real fills")
    ap.add_argument("--max-spend", type=float, help="with --costs: cap on rl spend in one drop")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_start = time.time()
    log(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
    jl = journal("eunoialab", a.hours)
    X, won, rnd, t, pf = lab_rows(a.lab, a.hours, jl)
    cost_specs = [(a.lab, jl, 1.0)]
    fresh_rounds = len(np.unique(rnd))
    parts = [(X, won, rnd, t)]
    for k, spec in enumerate(a.also):
        d, unit = spec.split(":")
        jo = journal(unit, a.hours)
        cost_specs.append((d, jo, 0.0))
        Xo, wo, ro, to, pfo = lab_rows(d, a.hours, jo)
        if len(Xo):
            parts.append((Xo, wo, ro + (k + 1) * 10 ** 7, to))
            pf = np.concatenate([pf, pfo]) if len(pfo) else pf
    if a.extra and Path(a.extra).exists():
        z = np.load(a.extra)
        keep = np.argsort(z["t"])[-a.extra_rows:]
        parts.append((z["X"][keep], z["won"][keep], z["rnd"][keep] - 10 ** 6, z["t"][keep]))
    X, won, rnd, t = (np.concatenate([p[i] for p in parts]) for i in range(4))
    log(f"rows {len(X)}, rounds {len(np.unique(rnd))} (EunoiaLab's last {a.hours:.0f} h: {fresh_rounds})")
    if fresh_rounds < a.min_rounds:
        log("not enough fresh rounds yet")
        return
    cur, cur_d = None, None
    if Path(a.out).exists():
        cur_d = json.loads(Path(a.out).read_text())
        cur = win_only(cur_d) if "trees" in cur_d else None
    costs = cost_trees(cost_specs, a.hours, a.half_life, 1.0) if a.costs else None
    if costs is not None:
        costs["max_spend"] = a.max_spend
    prem = fit_premium(pf) if len(pf) >= 200 else (cur.prem if cur else rl.Premium())
    w = 0.5 ** ((t.max() - t) / 3600 / a.half_life)
    first = {}
    for r, tt in zip(rnd, t):
        first[r] = min(tt, first.get(r, tt))
    order = sorted(first, key=first.get)
    grp = {r: (0 if i < 0.7 * len(order) else 1 if i < 0.85 * len(order) else 2) for i, r in enumerate(order)}
    g = np.array([grp[r] for r in rnd])
    te = g == 2
    pol, _ = model(X[g == 0], won[g == 0], w[g == 0], X[g == 1], won[g == 1], w[g == 1], prem, a.margin, a.trees)
    nv, ns = value(pol, X[te], won[te], rnd[te], prem)
    log(f"newest 15% ({len(np.unique(rnd[te]))} rounds): new policy {nv:+.3f} ± {ns:.3f} a round, "
        f"log-loss {logloss(pol.p_left(X[te]), won[te]):.4f}")
    if cur is not None:
        cur.prem = prem
        cv, cs = value(cur, X[te], won[te], rnd[te], prem)
        log(f"  current policy {cv:+.3f} ± {cs:.3f} a round, log-loss {logloss(cur.p_left(X[te]), won[te]):.4f}")
        if nv < cv:
            if costs is not None:
                cur_d.update(costs, trained_costs=time.time())
                write(a.out, cur_d)
                log("kept the current win model; cost trees refreshed")
            else:
                log("kept the current policy")
            return
    _, d = model(X[g < 2], won[g < 2], w[g < 2], X[te], won[te], w[te], prem, a.margin, a.trees)
    d.update(trained=time.time(), rows=int(len(X)), fresh_rounds=int(fresh_rounds))
    if costs is not None:
        d.update(costs, trained_costs=time.time())
    write(a.out, d)
    log(f"wrote {a.out} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
