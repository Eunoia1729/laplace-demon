# P&L of the opening bets, by forecast.
import json, glob, bisect, sys
import numpy as np
data, since = sys.argv[1], float(sys.argv[2])
ends = []
for f in sorted(glob.glob(f"{data}/raw/*/*.jsonl"))[-20:]:
    for l in open(f):
        if '"event":"game"' in l[:90] and '"dropping":false' in l:
            d = json.loads(l)
            if since <= d["t"] and d["data"].get("last_bucket"): ends.append((d["t"], d["data"]["last_bucket"]))
ends.sort(); et = [e[0] for e in ends]
# Stream the logs and keep only the opening bets: loading the whole files (hundreds of MB) ran the
# lab runner out of memory on the 1 GB VM.
def early(path, keep):
    out = []
    for l in open(path):
        if '"early"' in l:
            r = json.loads(l)
            if since <= r["t"] and r.get("kind") == "early" and keep(r):
                out.append(r)
    return out
dec = early(f"{data}/live/decisions.jsonl", lambda d: d["placed"])
buys = early(f"{data}/live/buys.jsonl", lambda b: b["ok"])
bt = [b["t"] for b in buys]
rows = []
for d in dec:
    side = d["placed"][0]; q = d["belief"] if side == "left" else 1 - d["belief"]
    i = bisect.bisect_left(bt, d["t"]); mine = [b for b in buys[i:i + 15] if b["frame"] == d["frame"] and b["side"] == side and b["t"] - d["t"] < 3]
    e = bisect.bisect_right(et, d["t"])
    if not mine or e >= len(ends): continue
    won = float(ends[e][1] == side); pr = [b["price"] for b in mine]
    rows.append((q, won, len(mine), np.mean(pr), sum(won - x for x in pr)))
r = np.array(rows)
print(f"opening bets {len(r)}  shares {r[:,2].sum():.0f}  won {r[:,1].mean():.2f}  avg fill {np.sum(r[:,3]*r[:,2])/r[:,2].sum():.3f}  pnl {r[:,4].sum():+.2f}  per bet {r[:,4].mean():+.3f} ± {r[:,4].std()/np.sqrt(len(r)):.3f}")
for lo, hi in ((.6, .65), (.65, .7), (.7, .8), (.8, 1.01)):
    s = r[(r[:, 0] >= lo) & (r[:, 0] < hi)]
    if len(s): print(f"  forecast {lo}-{hi}: n={len(s):3d} shares/bet {s[:,2].mean():.1f} won {s[:,1].mean():.2f} fill {s[:,3].mean():.3f} pnl/bet {s[:,4].mean():+.3f}")
