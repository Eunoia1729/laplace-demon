"""Build the training set for scripts/rl_train.py from an account's recorded rounds (laptop only: it reads
hundreds of MB).

    python scripts/rl_build.py --raw data/rl/raw --decisions data/rl/decisions.jsonl \
        --fills data/rl/decisions.jsonl:data/rl/buys.jsonl --fills data/rl/lab/decisions.jsonl:data/rl/lab/buys.jsonl \
        --out data/rl/set.npz

One row per game event while betting was open: the trader's logged belief at that event (decision rows carry
the event's exact timestamp), the price and quotes, depth from the positions, recent price and belief moves,
players online, and the round's outcome. Premium data comes from logged explore decisions and their fills.
"""
import argparse
import bisect
import glob
import json

import numpy as np

from demon import rl
from demon.board import DEFAULT_BOARD


def beliefs(path):
    out = {}
    for line in open(path):
        if '"kind"' in line[:40] or '"belief"' not in line:
            continue
        d = json.loads(line)
        if "kind" not in d:
            out[d["t"]] = (d["frontier"], d["belief"])
    return out


def build(raw, bel):
    rows, cur = [], None
    rid = 0

    def flush(outcome):
        nonlocal rid
        if cur and cur["rows"] and outcome in ("left", "right"):
            won = float(outcome == "left")
            for r in cur["rows"]:
                rows.append(r + [won, rid])
            rid += 1

    for f in sorted(glob.glob(f"{raw}/*/*.jsonl")):
        for line in open(f):
            head = line[:90]
            if '"event":"price"' in head:
                if cur is not None:
                    d = json.loads(line)["data"]
                    cur["ph"].append((d[0], d[1]))
                continue
            if '"event":"game"' not in head:
                continue
            e = json.loads(line)
            g, t = e["data"], e["t"]
            if not g.get("dropping"):
                if cur is not None:
                    flush(g.get("last_bucket"))
                    cur = None
                continue
            fr = g["frame"]
            if cur is None or fr < cur["frame"] - 30:
                cur = {"pos": {}, "ph": [], "rows": [], "frame": fr, "pb": None}
            cur["frame"] = fr
            for i, p in enumerate(g.get("positions") or []):
                cur["pos"][g["first_position"] + i] = p
            cur["ph"].append((fr, g["prices"]["left"]))
            if not g.get("betting_open") or t not in bel:
                continue
            frontier, b = bel[t]
            if frontier not in cur["pos"]:
                continue
            cl, cr = g["costs"]["left"], g["costs"]["right"]
            pl = g["prices"]["left"]
            prev_b, cur["pb"] = cur["pb"], b
            if fr <= 6 or not (0.02 <= cl <= 0.98 and 0.02 <= cr <= 0.98):
                continue
            fs = [x[0] for x in cur["ph"]]
            i1 = bisect.bisect_right(fs, fr - 6) - 1
            i5 = bisect.bisect_right(fs, fr - 30) - 1
            p1 = cur["ph"][i1][1] if i1 >= 0 else pl
            p5 = cur["ph"][i5][1] if i5 >= 0 else pl
            depth = cur["pos"][frontier][1] / DEFAULT_BOARD.last_row_y
            x = rl.features(b, pl, cl, cr, depth, fr, g.get("online", 50), p1, p5, prev_b)
            cur["rows"].append(list(x) + [t])
    return np.array(rows)


def premium_data(dec, buys):
    """(placed, depth, cost, physics gap, mean fill - quote, filled) per explore decision that placed shares."""
    fills = {}
    for line in open(buys):
        if '"explore"' in line:
            b = json.loads(line)
            if b.get("kind") == "explore" and b.get("ok"):
                fills.setdefault((b["frame"], b["side"]), []).append(b)
    out = []
    for line in open(dec):
        if '"explore"' not in line:
            continue
        d = json.loads(line)
        if d.get("kind") != "explore" or not d.get("placed") or d.get("src") == "flow":
            continue
        got = [b for b in fills.get((d["frame"], d["side"]), []) if 0 <= b["t"] - d["t"] < 3]
        cost = d["cost_left"] if d["side"] == "left" else d["cost_right"]
        q = d["belief"] if d["side"] == "left" else 1 - d["belief"]
        out.append((d["placed"], d["depth"], cost, q - cost,
                    (np.mean([b["price"] for b in got]) - cost) if got else np.nan, len(got)))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--fills", action="append", default=[], help="decisions.jsonl:buys.jsonl, repeatable")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = build(a.raw, beliefs(a.decisions))
    nf = len(rl.FEATURES)
    pf = np.concatenate([premium_data(*s.split(":")) for s in a.fills]) if a.fills else np.zeros((0, 6))
    ok = ~np.isnan(pf[:, 4])
    prem = rl.Premium.fit(pf[ok, 0], pf[ok, 1], pf[ok, 2], pf[ok, 3], pf[ok, 4], pf[:, 5].sum(), pf[:, 0].sum())
    np.savez_compressed(a.out, X=R[:, :nf], t=R[:, nf], won=R[:, nf + 1], rnd=R[:, nf + 2].astype(int),
                        prem_beta=prem.beta, prem_fill=prem.fill)
    print(f"rows {len(R)} rounds {len(np.unique(R[:, nf + 2]))}; premium fits {ok.sum()}: "
          f"{np.round(prem.beta, 4).tolist()} fill {prem.fill:.3f}")


if __name__ == "__main__":
    main()
