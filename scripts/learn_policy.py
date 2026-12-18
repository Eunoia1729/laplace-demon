"""Re-learn and score size tables from logged exploration (the learning loop's offline step).

    journalctl -u eunoialab -o short-unix --since @T0 > /tmp/j.txt
    python scripts/learn_policy.py --decisions lab/live/decisions.jsonl --buys lab/live/buys.jsonl \
        --journal /tmp/j.txt --since T0 [--current lab/policy.json] [--candidate other.json] [--out new.json]

Estimator: doubly robust. Every "explore" decision logs the share count k it took and that choice's
probability. Whether the chosen side won is known whatever k was, so the value of any other count k' at the
same moment is modelled directly as  n(k') * (won - cost - premium(k')), where n(k') is k' cut to what the
round's spend budget allowed and premium() is a small regression of fill price over the quote fitted on the
logged fills. The IPS term  1[k == k'] / prob * (pnl - model(k))  then removes the model's bias, and since
it only carries price errors (not the win/loss coin flip) the estimate is several times tighter than plain
IPS. On E21, split by rounds, differences between tables came out with s.e. 0.4-0.7 P10 against 1-2 for IPS.

The new table takes, cell by cell, the share count with the best estimate, moving away from the current
count only when the gain is at least `--z` s.e. and the new count was actually tried `--min-n` times.
"""
import argparse
import bisect
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

DEPTHS = (0.25, 0.5, 0.75, 0.9)
GAPS = (0.05, 0.1, 0.15, 0.2, 0.3)
TABLE = ((0, 1, 1, 5, 5), (1, 1, 3, 5, 5), (1, 3, 3, 5, 5), (1, 3, 3, 5, 5))
# Flow decisions (one per price event, --flow-gap) work at smaller gaps and cheaper quotes than the table: their
# own gap columns, and quotes from 0.03 up.
FLOW_GAPS = (0.02, 0.04, 0.06, 0.1, 0.15, 0.2, 0.3)
FLOW_TABLE = [[1, 1, 1, 1, 2, 3, 4]] * 4
DEFAULT_BUDGET = 10.0  # per-round explore spend of runs that predate the "budget" field


def cell(depth, gap, depths, gaps):
    i = max(0, bisect.bisect_right(depths, depth) - 1)
    j = bisect.bisect_right(gaps, gap) - 1
    return i, j  # j = -1: below the first gap column


def lines_since(path, since):
    """Lines of a time-ordered JSONL log with "t" >= since, found by bisecting on byte offsets (the logs are
    large and the VM is slow)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        lo, hi = 0, size
        while hi - lo > 1 << 16:
            mid = (lo + hi) // 2
            f.seek(mid)
            f.readline()
            line = f.readline()
            try:
                t = json.loads(line)["t"]
            except (ValueError, KeyError):
                lo = mid
                continue
            if t < since:
                lo = mid
            else:
                hi = mid
        f.seek(lo)
        if lo:
            f.readline()
        for line in f:
            yield line



def _paid(b):
    """A fill's cost: the reply's own figure when logged (since 18 Dec), else the old price field."""
    return b["paid"] if b.get("paid") is not None else (b.get("price") or 0.0)

def load(decisions, buys, journal, since, budget=DEFAULT_BUDGET):
    lands = []
    for line in open(journal):
        m = re.match(r"([\d.]+) .*landed (\w+):", line)
        if m and float(m.group(1)) >= since:
            lands.append((float(m.group(1)), m.group(2)))
    lt = [x[0] for x in lands]
    fills = defaultdict(list)
    for line in lines_since(buys, since):
        if b'"explore"' not in line and b'"flow"' not in line:
            continue
        b = json.loads(line)
        if b.get("kind") in ("explore", "flow") and b.get("ok") and b["t"] >= since:
            fills[(b["frame"], b["side"], b["kind"])].append(b)
    rows = []
    for line in lines_since(decisions, since):
        if b'"explore"' not in line:
            continue
        d = json.loads(line)
        if d.get("kind") != "explore" or d["t"] < since or "prob" not in d:
            continue
        i = bisect.bisect_right(lt, d["t"])
        if i >= len(lands):
            continue
        kind = "flow" if d.get("src") == "flow" else "explore"
        got = [b for b in fills.get((d["frame"], d["side"], kind), []) if 0 <= b["t"] - d["t"] < 3] if d["placed"] else []
        cost = d["cost_left"] if d["side"] == "left" else d["cost_right"]
        won = float(lands[i][1] == d["side"])
        room = d.get("budget", budget) - (d["spent"] - d["placed"] * cost)
        rows.append(dict(t=d["t"], k=d["k"], prob=d["prob"], won=won, placed=d["placed"], got=len(got),
                         paid=sum(_paid(b) for b in got), pnl=len(got) * won - sum(_paid(b) for b in got),
                         capn=int(max(0.0, room) // cost) if cost > 0 else 0,
                         depth=d["depth"], gap=d["gap"], cost=cost, frame=d["frame"], rnd=i, land_t=lands[i][0],
                         support=d.get("support", True), src=d.get("src", "game"), policy_k=d.get("policy_k"), tw=1.0))
    return rows


class Model:
    """Fill price over the quote, linear in (shares - 1, depth, quote, gap); and the fill rate."""

    def __init__(self, rows):
        X, y, w, fr = [], [], [], []
        for r in rows:
            if r["got"]:
                X.append(self.x(r, r["placed"]))
                y.append(r["paid"] / r["got"] - r["cost"])
                w.append(r["tw"])
            if r["placed"]:
                fr.append(r["got"] / r["placed"])
        if len(X) < 20:
            self.beta, self.fill = np.array([0.125, 0.015, 0.003, -0.177, 0.488, 0.0]), 1.0  # E21 fit
        else:
            sw = np.sqrt(np.array(w))[:, None]
            self.beta = np.linalg.lstsq(np.array(X) * sw, np.array(y) * sw[:, 0], rcond=None)[0]
            self.fill = float(np.mean(fr)) if fr else 1.0

    @staticmethod
    def x(r, n):
        return [1, n - 1, r["depth"], r["cost"], r["gap"], float(r.get("src") == "flow")]

    def value(self, r, k):
        n = r["placed"] if k == r["k"] else min(k, r["capn"])
        if n <= 0:
            return 0.0
        prem = self.beta @ np.array(self.x(r, n))
        return self.fill * n * (r["won"] - r["cost"] - prem)

    def dr(self, r, k):
        """Doubly robust value of taking k shares at this logged decision."""
        v = self.value(r, k)
        if r["k"] == k:
            v += (r["pnl"] - self.value(r, r["k"])) / r["prob"]
        return v


def for_src(tab, src):
    """A policy's table for decisions from this source: one table, or {"game": ..., "price": ...}."""
    if isinstance(tab, dict):
        return tab[src] if src in tab else tab["game"]
    return tab


def table_k(r, tab, depths=DEPTHS, gaps=GAPS):
    src = r.get("src", "game")
    if src == "flow":
        if not isinstance(tab, dict) or "flow" not in tab:
            return r["k"] if r.get("policy_k") is None else r["policy_k"]  # a policy without a flow table: the live rule
        i, j = cell(r["depth"], r["gap"], depths, FLOW_GAPS)
        return tab["flow"][i][j] if j >= 0 and r["frame"] > 6 else 0
    tab = for_src(tab, src)
    i, j = cell(r["depth"], r["gap"], depths, gaps)
    return tab[i][j] if (j >= 0 and r["support"] and r["frame"] > 6 and r["cost"] >= 0.15) else 0


def per_round(rows, model, tab, depths=DEPTHS, gaps=GAPS):
    """Doubly robust value of following `tab` (0 outside its support), summed per round: {round: (value, weight)}."""
    out = {}
    for r in rows:
        v, w = out.get(r["rnd"], (0.0, r["tw"]))
        out[r["rnd"]] = (v + model.dr(r, table_k(r, tab, depths, gaps)), w)
    return out


def wstat(v, w):
    """Weighted mean and s.e., in P10 units."""
    v, w = np.asarray(v, float), np.asarray(w, float)
    m = (w * v).sum() / w.sum()
    return 10 * m, 10 * np.sqrt((w ** 2 * (v - m) ** 2).sum()) / w.sum()


def diff(rows, model, tab_a, tab_b, depths=DEPTHS, gaps=GAPS):
    """Per-round values of tab_a minus tab_b, with weights and landing times, aligned by round."""
    a, b = per_round(rows, model, tab_a, depths, gaps), per_round(rows, model, tab_b, depths, gaps)
    land = {r["rnd"]: r["land_t"] for r in rows}
    keys = sorted(a)
    return (np.array([a[x][0] - b[x][0] for x in keys]), np.array([a[x][1] for x in keys]),
            np.array([land[x] for x in keys]))


def relearn(rows, model, table, depths=DEPTHS, gaps=GAPS, kmax=10, min_n=30, z=2.0, verbose=False, flow=False):
    """Re-learn a table cell by cell; a {"game": ..., "price": ...} policy is re-learned per decision source."""
    if isinstance(table, dict):
        out = {}
        for src in table:
            if verbose:
                print(f"-- decisions on {src} events")
            out[src] = relearn([r for r in rows if r.get("src", "game") == src], model, table[src], depths,
                               FLOW_GAPS if src == "flow" else gaps, kmax, min_n, z, verbose, flow=src == "flow")
        return out
    groups = defaultdict(list)
    for r in rows:
        if r["frame"] <= 6:
            key = ("opening",)
        elif r["cost"] < 0.15 and not flow:
            key = ("cheap", cell(r["depth"], r["gap"], depths, gaps)[0])
        else:
            key = cell(r["depth"], r["gap"], depths, gaps)
        groups[key].append(r)
    new = [list(row) for row in table]
    if verbose:
        print("cell (depth row, gap col): current k -> best k  [gain ± s.e. per decision; times tried]")
    for key in sorted(groups, key=str):
        rs = groups[key]
        w = np.array([r["tw"] for r in rs])
        in_table = len(key) == 2 and isinstance(key[0], (int, np.integer)) and key[1] >= 0
        cur = table[key[0]][key[1]] if in_table else 0
        base = np.array([model.dr(r, cur) for r in rs])
        best = None
        for k in range(kmax + 1):
            tried = sum(r["k"] == k for r in rs)
            if k == cur or tried < min_n:
                continue
            d = np.array([model.dr(r, k) for r in rs]) - base
            m, se = wstat(d, w)
            if best is None or m > best[1]:
                best = (k, m / 10, se / 10, tried)
        if best is None:
            continue
        move = best[1] >= z * best[2] and best[1] > 0
        if verbose:
            tag = ("CHANGE" if in_table else "widen?") if move else ""
            print(f"  {str(key):14s} {cur} -> {best[0]}  [{best[1]:+.3f} ± {best[2]:.3f}; tried {best[3]}] {tag}")
        if move and in_table:
            new[key[0]][key[1]] = best[0]
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--buys", required=True)
    ap.add_argument("--journal", required=True, help="journalctl -o short-unix output for the trading unit")
    ap.add_argument("--since", type=float, default=0)
    ap.add_argument("--current", help="current policy JSON (default: the built-in table)")
    ap.add_argument("--candidate", action="append", default=[], help="also score this policy JSON; repeatable")
    ap.add_argument("--half-life", type=float, default=0, help="hours; weight decisions by 0.5 ** (age / half-life)")
    ap.add_argument("--out", help="write the re-learned table here")
    ap.add_argument("--budget", type=float, default=DEFAULT_BUDGET, help="explore spend per round, for logs without it")
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--z", type=float, default=2.0)
    a = ap.parse_args()
    depths, gaps, table = DEPTHS, GAPS, [list(r) for r in TABLE]
    if a.current:
        pf = json.loads(Path(a.current).read_text())
        tab = pf["table"]
        table = {k: [list(r) for r in v] for k, v in tab.items()} if isinstance(tab, dict) else [list(r) for r in tab]
        depths, gaps = tuple(pf["depths"]), tuple(pf["gaps"])
    rows = load(a.decisions, a.buys, a.journal, a.since, a.budget)
    if not rows:
        print("no logged exploration decisions")
        return
    tmax = max(r["t"] for r in rows)
    for r in rows:
        r["tw"] = 0.5 ** ((tmax - r["t"]) / 3600 / a.half_life) if a.half_life > 0 else 1.0
    print(f"decisions {len(rows)}, rounds {len({r['rnd'] for r in rows})}, pnl {sum(r['pnl'] for r in rows):+.1f}")
    model = Model(rows)
    print("premium model [1, n-1, depth, quote, gap]:", np.round(model.beta, 3), f" fill rate {model.fill:.2f}\n")
    new = relearn(rows, model, table, depths, gaps, a.kmax, a.min_n, a.z, verbose=True)
    v, w = zip(*per_round(rows, model, table, depths, gaps).values())
    print(f"\nDR P10: current {wstat(v, w)[0]:+.2f} ± {wstat(v, w)[1]:.2f}")
    for name, tab in [("relearned", new)] + [(c, json.loads(Path(c).read_text())["table"]) for c in a.candidate]:
        d, w, _ = diff(rows, model, tab, table, depths, gaps)
        print(f"  {name:20s} minus current {wstat(d, w)[0]:+.2f} ± {wstat(d, w)[1]:.2f}")
    if a.out:
        Path(a.out).write_text(json.dumps({"depths": depths, "gaps": gaps, "table": new}) + "\n")
        print("wrote", a.out)


if __name__ == "__main__":
    main()
