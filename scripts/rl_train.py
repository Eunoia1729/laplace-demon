"""Train the side-and-size policy (demon.rl) by policy gradient on logged decisions, and score it.

    python scripts/rl_train.py --npz data/rl/set.npz --out lab/rl_policy.json            # offline, laptop
    sudo .venv/bin/python scripts/rl_train.py --lab lab --out lab/rl_policy.json --hours 48 # the VM's loop

Every logged decision point becomes one training row: features X, and the round's outcome. The return of
each action follows from the outcome (demon.rl.returns), so the gradient of expected return is exact for the
side and needs no importance weights; only fills are modelled (Premium, refitted on our own logged fills).
Rows are split by round, by time: the last --val share of rounds scores the policy against holding and
against the current rules (side from the recalibrated forecast, size from the table). With --lab the new
policy is written only if it beats the current one on those held-out rounds.
"""
import argparse
import bisect
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from demon import rl  # noqa: E402
from demon.rl import ACTIONS, N_ACT, Policy, Premium  # noqa: E402

TABLE = ((0, 1, 1, 5, 5), (1, 1, 3, 5, 5), (1, 3, 3, 5, 5), (1, 3, 3, 5, 5))
DEPTHS, GAPS = (0.25, 0.5, 0.75, 0.9), (0.05, 0.1, 0.15, 0.2, 0.3)


def rule_returns(X, won, prem, table=TABLE, cap=8):
    """Per-row return of the current rules: side and gap from the recalibrated forecast, k from the table."""
    from demon.live import ensemble_forecast, table_size
    b = 1 / (1 + np.exp(-X[:, 0]))
    pl = 1 / (1 + np.exp(-X[:, 1]))
    cl, cr = b - X[:, 2], 1 - b - X[:, 3]
    out = np.zeros(len(X))
    for i in range(len(X)):
        depth, frame = X[i, 4], X[i, 5] * 500
        q = ensemble_forecast(b[i], pl[i], depth)
        gl, gr = q - cl[i], 1 - q - cr[i]
        left = gl > gr
        gap, cost = (gl, cl[i]) if left else (gr, cr[i])
        if frame <= 6 or gap < 0.05 or cost < 0.15:
            continue
        k = min(table_size(depth, gap, DEPTHS, GAPS, table), cap)
        if k:
            w = won[i] if left else 1 - won[i]
            g = X[i, 2] if left else X[i, 3]
            out[i] = prem.fill * k * (w - cost - Premium.design(k, depth, cost, g) @ prem.beta)
    return out


def per_round(v, rnd):
    keys, inv = np.unique(rnd, return_inverse=True)
    return np.bincount(inv, weights=v, minlength=len(keys))


def score(name, v, rnd):
    r = per_round(v, rnd)
    print(f"  {name:22s} {r.mean():+.3f} ± {r.std() / np.sqrt(len(r)):.3f} a round  ({len(r)} rounds)")
    return r


def train(X, won, rnd, prem, init=None, epochs=12, lr=1e-3, batch=4096, tau=0.01, hidden=64, seed=0, verbose=True):
    """Maximise mean_i sum_a pi(a|x_i) R_ia + tau * entropy over the training rows (mirrored too)."""
    Xa = np.concatenate([X, rl.mirror(X)])
    wa = np.concatenate([won, 1 - won])
    R = rl.returns(Xa, wa, prem)
    if init is None:
        mean, std = Xa.mean(0), Xa.std(0) + 1e-6
        pol = Policy.new(mean, std, hidden, seed)
    else:
        pol = init
    keys = ["W1", "b1", "W2", "b2", "W3", "b3"]
    m = {k: np.zeros_like(pol.p[k]) for k in keys}
    v = {k: np.zeros_like(pol.p[k]) for k in keys}
    rng = np.random.default_rng(seed)
    step = 0
    for ep in range(epochs):
        order = rng.permutation(len(Xa))
        tot = 0.0
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            Z, H1, H2, L = pol.forward(Xa[idx])
            L = L - L.max(1, keepdims=True)
            P = np.exp(L)
            P /= P.sum(1, keepdims=True)
            Ri = R[idx]
            val = (P * Ri).sum(1, keepdims=True)
            logp = np.log(P + 1e-12)
            ent = -(P * logp).sum(1, keepdims=True)
            G = P * (Ri - val) - tau * P * (logp + ent)  # d objective / d logits
            G /= len(idx)
            tot += val.sum()
            gW3, gb3 = H2.T @ G, G.sum(0)
            D2 = (G @ pol.p["W3"].T) * (1 - H2 ** 2)
            gW2, gb2 = H1.T @ D2, D2.sum(0)
            D1 = (D2 @ pol.p["W2"].T) * (1 - H1 ** 2)
            gW1, gb1 = Z.T @ D1, D1.sum(0)
            step += 1
            for k, g in zip(keys, (gW1, gb1, gW2, gb2, gW3, gb3)):
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                mh, vh = m[k] / (1 - 0.9 ** step), v[k] / (1 - 0.999 ** step)
                pol.p[k] += lr * mh / (np.sqrt(vh) + 1e-8)  # ascent
        if verbose:
            print(f"  epoch {ep}: train value {tot / len(Xa):+.4f} per decision")
    return pol


def policy_value(pol, X, won, prem, greedy=True):
    R = rl.returns(X, won, prem)
    P = pol.probs(X)
    if greedy:
        return R[np.arange(len(X)), P.argmax(1)]
    return (P * R).sum(1)


# ------------------------------------------------------------------ data from EunoiaLab's own "rl" log rows

def lab_rows(lab, hours, journal_text):
    """X, won, rnd, t from lab/live/decisions.jsonl rows of kind "rl"; premium fit data from their fills."""
    from learn_policy import lines_since
    since = time.time() - hours * 3600
    lands = []
    for line in journal_text.splitlines():
        m = re.match(r"([\d.]+) .*landed (\w+):", line)
        if m and float(m.group(1)) >= since:
            lands.append((float(m.group(1)), m.group(2)))
    lt = [x[0] for x in lands]
    fills = defaultdict(list)
    for line in lines_since(f"{lab}/live/buys.jsonl", since):
        if b'"rl"' in line:
            b = json.loads(line)
            if b.get("kind") == "rl" and b.get("ok"):
                fills[(b["frame"], b["side"])].append(b)
    X, won, rnd, t, pf = [], [], [], [], []
    for line in lines_since(f"{lab}/live/decisions.jsonl", since):
        if b'"rl"' not in line:
            continue
        d = json.loads(line)
        if d.get("kind") != "rl" or d["t"] < since:
            continue
        i = bisect.bisect_right(lt, d["t"])
        if i >= len(lands):
            continue
        X.append(d["x"])
        won.append(float(lands[i][1] == "left"))
        rnd.append(i)
        t.append(d["t"])
        if d["placed"]:
            got = [b for b in fills.get((d["frame"], d["side"]), []) if 0 <= b["t"] - d["t"] < 3]
            cost = d["cost_left"] if d["side"] == "left" else d["cost_right"]
            gap = d["x"][2] if d["side"] == "left" else d["x"][3]
            pf.append((d["placed"], d["depth"], cost, gap,
                       (np.mean([b["price"] for b in got]) - cost) if got else np.nan, len(got)))
    pf = np.array(pf) if pf else np.zeros((0, 6))
    return np.array(X), np.array(won), np.array(rnd), np.array(t), pf


def fit_premium(pf):
    ok = ~np.isnan(pf[:, 4]) if len(pf) else np.zeros(0, bool)
    return Premium.fit(pf[ok, 0], pf[ok, 1], pf[ok, 2], pf[ok, 3], pf[ok, 4], pf[:, 5].sum(), pf[:, 0].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", help="a set built by scripts/rl_build.py")
    ap.add_argument("--lab", help="EunoiaLab's data dir: train on its own rl rows")
    ap.add_argument("--hours", type=float, default=48)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--min-rounds", type=int, default=300, help="--lab: need this many rounds to retrain")
    ap.add_argument("--extra", help="--lab: also train on this rl_build set (older rounds, e.g. EunoiaBot's)")
    ap.add_argument("--extra-rows", type=int, default=120000)
    ap.add_argument("--prem", help="premium as JSON {\"beta\": [...], \"fill\": f} instead of the fitted one")
    a = ap.parse_args()

    if a.npz:
        z = np.load(a.npz)
        X, won, rnd, t = z["X"], z["won"], z["rnd"], z["t"]
        prem = Premium(z["prem_beta"], float(z["prem_fill"]))
    else:
        import subprocess
        j = subprocess.run(["journalctl", "-u", "eunoialab", "-o", "short-unix", "--since", f"-{int(a.hours) + 1}h",
                            "--no-pager", "-g", "landed"], capture_output=True, text=True).stdout
        X, won, rnd, t, pf = lab_rows(a.lab, a.hours, j)
        if len(pf) >= 200:
            prem = fit_premium(pf)
        else:  # too few of our own fills yet: the one the current policy was trained with
            cur_meta = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
            prem = Premium(**cur_meta["premium"]) if "premium" in cur_meta else Premium()
        if a.extra and len(X):
            z = np.load(a.extra)
            keep = np.argsort(z["t"])[-a.extra_rows:]  # the newest rows: memory on the VM
            X = np.concatenate([z["X"][keep], X])
            won = np.concatenate([z["won"][keep], won])
            rnd = np.concatenate([z["rnd"][keep] - 10 ** 6, rnd])
            t = np.concatenate([z["t"][keep], t])
    if a.prem:
        prem = Premium(**json.loads(a.prem))
    nr = len(np.unique(rnd))
    print(f"rows {len(X)}  rounds {nr}  premium {np.round(prem.beta, 3).tolist()} fill {prem.fill:.3f}")
    if a.lab and len(np.unique(rnd[rnd >= 0])) < a.min_rounds:
        print("not enough rounds yet")
        return
    order = np.argsort(t, kind="stable")
    X, won, rnd, t = X[order], won[order], rnd[order], t[order]
    rounds = np.unique(rnd[np.argsort(t)])
    cut_t = np.quantile(t, 1 - a.val)
    va = t >= cut_t
    tr = ~va
    cur = Policy.load(a.out) if Path(a.out).exists() else None
    pol = train(X[tr], won[tr], rnd[tr], prem, init=None, epochs=a.epochs, hidden=a.hidden, tau=a.tau)
    print(f"held-out: last {a.val:.0%} of rows")
    new_g = score("policy (greedy)", policy_value(pol, X[va], won[va], prem), rnd[va])
    score("policy (sampled)", policy_value(pol, X[va], won[va], prem, greedy=False), rnd[va])
    d = None
    if not a.lab:  # the rules need demon.live (numba, httpx): too heavy for the VM's loop
        rule = score("rules (forecast+table)", rule_returns(X[va], won[va], prem), rnd[va])
        d = new_g - rule
        print(f"  policy - rules         {d.mean():+.3f} ± {d.std() / np.sqrt(len(d)):.3f} a round")
    if cur is not None:
        old = score("current policy", policy_value(cur, X[va], won[va], prem), rnd[va])
        dd = new_g - old
        print(f"  new - current          {dd.mean():+.3f} ± {dd.std() / np.sqrt(len(dd)):.3f} a round")
        if dd.mean() <= 0:
            print("kept the current policy")
            return
    # Refit on everything for deployment, with the held-out check passed.
    pol = train(X, won, rnd, prem, init=None, epochs=a.epochs, hidden=a.hidden, tau=a.tau, verbose=False)
    acts = np.bincount(pol.probs(X[va]).argmax(1), minlength=N_ACT)
    print("held-out greedy actions:", {f"{s or 'hold'}{k or ''}": int(c) for (s, k), c in zip(ACTIONS, acts)})
    pol.save(a.out, premium=prem.to_dict(), trained=time.time(), rows=int(len(X)), rounds=int(nr),
             val_vs_rules=None if d is None else [float(d.mean()), float(d.std() / np.sqrt(len(d)))])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
