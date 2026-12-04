"""Re-learn the size table from logged exploration (the learning loop's offline step).

    journalctl -u eunoialab -o short-unix --since @T0 > /tmp/j.txt
    python scripts/learn_policy.py --decisions lab/live/decisions.jsonl --buys lab/live/buys.jsonl \
        --journal /tmp/j.txt --since T0 [--current lab/policy.json] --out lab/policy_candidate.json

Every "explore" decision logs the share count k it took and the probability of that choice, so the value
of any share count in any cell can be estimated without a fill model, by inverse propensity weighting
(self-normalised). The new table takes, cell by cell, the share count with the best estimate, but only
moves away from the current count when the gain is at least `--z` standard errors and both counts have
`--min-n` samples. Cells outside the current support (gap below the first column, cheap quotes, the
opening frames) are reported as candidates for widening. Finally the new and current tables are compared
on all logged decisions.
"""
import argparse
import bisect
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

DEPTHS = (0.25, 0.5, 0.75, 0.9)
GAPS = (0.05, 0.1, 0.15, 0.2, 0.3)
TABLE = ((0, 1, 1, 5, 5), (1, 1, 3, 5, 5), (1, 3, 3, 5, 5), (1, 3, 3, 5, 5))


def cell(depth, gap, depths, gaps):
    i = max(0, bisect.bisect_right(depths, depth) - 1)
    j = bisect.bisect_right(gaps, gap) - 1
    return i, j  # j = -1: below the first gap column


def load(a):
    lands = []
    for line in open(a.journal):
        m = re.match(r"([\d.]+) .*landed (\w+):", line)
        if m and float(m.group(1)) >= a.since:
            lands.append((float(m.group(1)), m.group(2)))
    lt = [x[0] for x in lands]
    fills = defaultdict(list)
    for line in open(a.buys):
        b = json.loads(line)
        if b.get("kind") == "explore" and b.get("ok") and b["t"] >= a.since:
            fills[(b["frame"], b["side"])].append(b)
    rows = []
    for line in open(a.decisions):
        d = json.loads(line)
        if d.get("kind") != "explore" or d["t"] < a.since or "prob" not in d:
            continue
        i = bisect.bisect_right(lt, d["t"])
        if i >= len(lands):
            continue
        won = float(lands[i][1] == d["side"])
        got = [b for b in fills.get((d["frame"], d["side"]), []) if 0 <= b["t"] - d["t"] < 3] if d["placed"] else []
        cost = d["cost_left"] if d["side"] == "left" else d["cost_right"]
        rows.append(dict(k=d["k"], prob=d["prob"], pnl=len(got) * won - sum(b["price"] for b in got),
                         depth=d["depth"], gap=d["gap"], cost=cost, frame=d["frame"], rnd=i,
                         support=d.get("support", True)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--buys", required=True)
    ap.add_argument("--journal", required=True, help="journalctl -o short-unix output for the trading unit")
    ap.add_argument("--since", type=float, default=0)
    ap.add_argument("--current", help="current policy JSON (default: the built-in table)")
    ap.add_argument("--out")
    ap.add_argument("--candidate", help="score this policy JSON against the current one instead of the re-learned table")
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--z", type=float, default=2.0)
    a = ap.parse_args()
    depths, gaps, table = DEPTHS, GAPS, [list(r) for r in TABLE]
    if a.current:
        pf = json.loads(Path(a.current).read_text())
        depths, gaps, table = tuple(pf["depths"]), tuple(pf["gaps"]), [list(r) for r in pf["table"]]
    rows = load(a)
    print(f"decisions {len(rows)}, rounds {len({r['rnd'] for r in rows})}, "
          f"with k>0 {sum(r['k'] > 0 for r in rows)}, pnl {sum(r['pnl'] for r in rows):+.1f}")

    def est(rs, k):
        """Self-normalised IPS estimate of the value per decision of always taking k, with its s.e."""
        w = np.array([(r["k"] == k) / r["prob"] for r in rs])
        if w.sum() == 0:
            return np.nan, np.nan, 0
        v = np.array([r["pnl"] for r in rs])
        m = (w * v).sum() / w.sum()
        se = np.sqrt(((w * (v - m)) ** 2).sum()) / w.sum()
        return m, se, int((w > 0).sum())

    groups = defaultdict(list)
    for r in rows:
        if r["frame"] <= 6:
            key = ("opening",)
        elif r["cost"] < 0.15:
            key = ("cheap", cell(r["depth"], r["gap"], depths, gaps)[0])
        else:
            key = cell(r["depth"], r["gap"], depths, gaps)
        groups[key].append(r)
    new = [row[:] for row in table]
    print("\ncell (depth row, gap col): current k -> best k  [estimate ± s.e. per decision, n]")
    for key in sorted(groups, key=str):
        rs = groups[key]
        ests = {k: est(rs, k) for k in range(a.kmax + 1)}
        ok = {k: e for k, e in ests.items() if e[2] >= a.min_n}
        if not ok:
            continue
        kb = max(ok, key=lambda k: ok[k][0])
        in_table = len(key) == 2 and key[1] >= 0 and isinstance(key[0], (int, np.integer))
        cur = table[key[0]][key[1]] if in_table else 0
        ec = ests.get(cur, (np.nan, np.nan, 0))
        gain = ok[kb][0] - ec[0]
        se = np.hypot(ok[kb][1], ec[1]) if ec[2] else np.inf
        move = ec[2] >= a.min_n and kb != cur and gain >= a.z * se
        tag = "CHANGE" if move and in_table else ("widen?" if move else "")
        print(f"  {str(key):14s} {cur} -> {kb}  [{ok[kb][0]:+.3f} ± {ok[kb][1]:.3f}, n={ok[kb][2]}; "
              f"current {ec[0]:+.3f} ± {ec[1]:.3f}, n={ec[2]}] {tag}")
        if move and in_table:
            new[key[0]][key[1]] = kb

    def policy_value(tab):
        """IPS value (per round) of following `tab` in support and 0 outside, over all logged decisions."""
        per = defaultdict(float)
        for r in rows:
            i, j = cell(r["depth"], r["gap"], depths, gaps)
            k = tab[i][j] if (j >= 0 and r["support"] and r["frame"] > 6 and r["cost"] >= 0.15) else 0
            per[r["rnd"]] += (r["k"] == k) * r["pnl"] / r["prob"]
        v = np.array(list(per.values()))
        return 10 * v.mean(), 10 * v.std() / np.sqrt(len(v)), v

    if a.candidate:
        new = json.loads(Path(a.candidate).read_text())["table"]
        print("\nscoring candidate", a.candidate)
    vc, sc, xc = policy_value(table)
    vn, sn, xn = policy_value(new)
    d = xn - xc
    print(f"\nIPS P10: current {vc:+.2f} ± {sc:.2f}   new {vn:+.2f} ± {sn:.2f}   "
          f"new - current {10 * d.mean():+.2f} ± {10 * d.std() / np.sqrt(len(d)):.2f}")
    if a.out:
        Path(a.out).write_text(json.dumps({"depths": depths, "gaps": gaps, "table": new}) + "\n")
        print("wrote", a.out)


if __name__ == "__main__":
    main()
