"""Train the GBDT policy (demon.rl.GBDTPolicy) on a set built by scripts/rl_build.py. Laptop only: it needs
lightgbm and scikit-learn, which the VM doesn't have; the output is plain JSON the trader reads with numpy.

    python scripts/gbdt_train.py --npz data/rl/set_bot.npz --out data/rl/gbdt_policy.json --margin 0.03

Rounds are ordered by time. With --eval, the trees fit on the first 60%, the isotonic map on the next 20%,
and the last 20% scores the expected-value policy against the network policy and the rules. The exported
policy fits the trees on the first 80% and calibrates on the newest 20%.
"""
import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from demon import rl  # noqa: E402

PARAMS = dict(n_estimators=300, learning_rate=0.06, num_leaves=31, min_child_samples=400, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, verbose=-1)


def splits(t, rnd, cuts):
    first = {}
    for r, tt in zip(rnd, t):
        first[r] = min(tt, first.get(r, tt))
    order = sorted(first, key=first.get)
    edges = [int(c * len(order)) for c in cuts]
    group = {r: sum(i >= e for e in edges) for i, r in enumerate(order)}
    return np.array([group[r] for r in rnd])


COST_PARAMS = dict(n_estimators=150, learning_rate=0.06, num_leaves=15, min_child_samples=200, subsample=0.8,
                   subsample_freq=1, verbose=-1)


def export(booster):
    """LightGBM trees as (feature, threshold, left, right, leaf values) lists; a child < 0 is leaf ~child."""
    trees = []
    for tr in booster.dump_model()["tree_info"]:
        feat, thr, left, right, leaf = [], [], [], [], []

        def walk(node):
            if "leaf_value" in node:
                leaf.append(node["leaf_value"])
                return ~(len(leaf) - 1)
            assert node["decision_type"] == "<="
            i = len(feat)
            feat.append(node["split_feature"])
            thr.append(node["threshold"])
            left.append(0)
            right.append(0)
            left[i] = walk(node["left_child"])
            right[i] = walk(node["right_child"])
            return i

        root = walk(tr["tree_structure"])
        if root < 0:  # a single-leaf tree: route everything to its leaf
            feat, thr, left, right = [0], [0.0], [root], [root]
        trees.append([feat, thr, left, right, leaf])
    return trees


def fit_costs(fills):
    """GBDT regressors for the fill share and the price over the quote, from scripts/fills_build.py rows."""
    z = np.load(fills)
    F, filled, paid = z["F"], z["filled"], z["paid"]
    n, cost = F[:, 10], F[:, 2]
    mf = lgb.LGBMRegressor(**COST_PARAMS).fit(F, filled / n)
    h = filled > 0
    mp = lgb.LGBMRegressor(**COST_PARAMS).fit(F[h], paid[h] / filled[h] - cost[h], sample_weight=filled[h])
    out = {"fill_trees": export(mf.booster_), "prem_trees": export(mp.booster_)}
    for key, m in (("fill_trees", mf), ("prem_trees", mp)):
        mine = np.array([rl.GBDTPolicy._sum(out[key], f) for f in F[:200]])
        assert np.allclose(mine, m.predict(F[:200]), atol=1e-6), f"exported {key} disagree with lightgbm"
    print(f"cost trees fitted on {len(F)} placed decisions")
    return out


def fit(X, won, cal_X, cal_won, prem, margin):
    m = lgb.LGBMClassifier(**PARAMS).fit(np.vstack([X, rl.mirror(X)]), np.concatenate([won, 1 - won]))
    trees = export(m.booster_)
    pol = rl.GBDTPolicy({"trees": trees, "iso_x": [0, 1], "iso_y": [0, 1], "premium": prem.to_dict(),
                         "margin": margin})
    raw = pol.p_left(cal_X)
    ref = 0.5 * (m.predict_proba(cal_X[:200])[:, 1] + 1 - m.predict_proba(rl.mirror(cal_X[:200]))[:, 1])
    assert np.allclose(raw[:200], ref, atol=1e-6), "exported trees disagree with lightgbm"
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3).fit(raw, cal_won)
    pol.iso_x, pol.iso_y = iso.X_thresholds_, iso.y_thresholds_
    return pol, {"trees": trees, "iso_x": pol.iso_x.tolist(), "iso_y": pol.iso_y.tolist(),
                 "premium": prem.to_dict(), "margin": margin}


def per_round(v, rnd):
    _, inv = np.unique(rnd, return_inverse=True)
    pr = np.bincount(inv, weights=v)
    return pr.mean(), pr.std(ddof=1) / np.sqrt(len(pr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out")
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--fills", help="scripts/fills_build.py output: use GBDT cost models instead of the premium")
    ap.add_argument("--lab", type=float, default=1.0, help="with --fills: 1 if the policy trades on EunoiaLab")
    ap.add_argument("--max-spend", type=float, help="with --fills: cap on rl spend in one drop")
    a = ap.parse_args()
    z = np.load(a.npz)
    X, won, rnd, t = z["X"], z["won"], z["rnd"], z["t"]
    prem = rl.Premium(z["prem_beta"], float(z["prem_fill"]))
    if a.eval:
        import rl_train
        g = splits(t, rnd, [0.6, 0.8])
        pol, _ = fit(X[g == 0], won[g == 0], X[g == 1], won[g == 1], prem, a.margin)
        te = g == 2
        R = rl.returns(X[te], won[te], prem)
        pick = pol.probs(X[te]).argmax(axis=1)
        v = R[np.arange(len(pick)), pick]
        shares = pol.sizes[pick].sum() / len(np.unique(rnd[te]))
        print("gbdt policy  %+.3f (%.3f) per round, %.1f shares a round" % (*per_round(v, rnd[te]), shares))
        nn = rl_train.train(X[g < 2], won[g < 2], rnd[g < 2], prem, verbose=False)
        print("network      %+.3f (%.3f)" % per_round(rl_train.policy_value(nn, X[te], won[te], prem), rnd[te]))
        print("rules        %+.3f (%.3f)" % per_round(rl_train.rule_returns(X[te], won[te], prem), rnd[te]))
    if a.out:
        g = splits(t, rnd, [0.8])
        _, d = fit(X[g == 0], won[g == 0], X[g == 1], won[g == 1], prem, a.margin)
        if a.fills:
            d.update(fit_costs(a.fills), lab=a.lab, max_spend=a.max_spend)
        tmp = Path(a.out + ".tmp")
        tmp.write_text(json.dumps(d))
        tmp.replace(a.out)
        print(f"wrote {a.out}: {len(d['trees'])} trees, margin {a.margin}")


if __name__ == "__main__":
    main()
