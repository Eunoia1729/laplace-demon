"""Collect real RL fills for the GBDT cost models (scripts/gbdt_train.py --fills). Laptop only.

    python scripts/fills_build.py --acct bot:dec.jsonl:buys.jsonl:landed.txt:0 \
        --acct lab:dec.jsonl:buys.jsonl:landed.txt:1 --out data/rl/fills.npz

Each --acct gives that account's decision and buy logs (rows of kind "rl"), its journal's landed lines
(journalctl -o short-unix -g landed) and a flag for "trades on EunoiaLab" (it pays more: it buys after
EunoiaBot). One row per placed decision: the side-oriented cost features (demon.rl.cost_features), the
round's outcome, the shares filled and the points paid.
"""
import argparse
import bisect
import collections
import json
import re

import numpy as np

from demon import rl


def account(dec, buys, landed, lab):
    """dec, buys, landed: iterables of lines (str or bytes) of the decision log, buy log and landed lines."""
    dec, buys, landed = ((x.decode() if isinstance(x, bytes) else x for x in it) for it in (dec, buys, landed))
    land = []
    for line in landed:
        m = re.match(r"([\d.]+) .*landed (\w+):", line)
        if m:
            land.append((float(m.group(1)), m.group(2)))
    lt = [x[0] for x in land]
    fills = collections.defaultdict(list)
    for line in buys:
        if '"rl"' in line:
            b = json.loads(line)
            if b.get("kind") == "rl" and b.get("ok"):
                fills[(b["frame"], b["side"])].append(b)
    rows = []
    for line in dec:
        if '"rl"' not in line:
            continue
        d = json.loads(line)
        if d.get("kind") != "rl" or not d.get("placed"):
            continue
        i = bisect.bisect_right(lt, d["t"])
        if i >= len(lt) or lt[i] - d["t"] > 40:
            continue
        s, n = d["side"], d["placed"]
        cost = d["cost_left"] if s == "left" else d["cost_right"]
        got = [b for b in fills[(d["frame"], s)] if 0 <= b["t"] - d["t"] < 3][:n]
        f = rl.cost_features(np.array(d["x"]), s, n, d["spent"] - n * cost, lab)
        rows.append(list(f) + [d["t"], float(land[i][1] == s), len(got), sum(b["paid"] if b.get("paid") is not None else (b.get("price") or 0.0) for b in got),
                               float(d["a"] == d["greedy"])])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acct", action="append", required=True, help="name:decisions:buys:landed:lab_flag")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for spec in a.acct:
        _, dec, buys, landed, lab = spec.split(":")
        rows += account(open(dec), open(buys), open(landed), float(lab))
    A = np.array(rows)
    A = A[np.argsort(A[:, -5])]
    k = len(rl.COST_FEATURES)
    np.savez_compressed(a.out, F=A[:, :k], t=A[:, k], won=A[:, k + 1], filled=A[:, k + 2], paid=A[:, k + 3],
                        greedy=A[:, k + 4])
    print(f"{len(A)} placed decisions, {int(A[:, k - 3].sum())} shares placed, {int(A[:, k + 2].sum())} filled")


if __name__ == "__main__":
    main()
