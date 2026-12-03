"""How is a bot doing since a given time? Points per 10 rounds, P&L by strategy, and the hourly board.

    python scripts/lab_report.py --unit eunoialab --data lab --since 1796115141

Reads the service's journal (one "round N landed ..." line per round) and the bot's own logs.
Resets are left out of the P&L: a jump back to 10 points isn't trading.
"""
import argparse
import bisect
import glob
import json
import re
import subprocess
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--unit", default="eunoialab")
ap.add_argument("--data", default="lab")
ap.add_argument("--since", type=float, required=True, help="unix time")
a = ap.parse_args()

out = subprocess.run(["journalctl", "-u", a.unit, "--since", f"@{int(a.since)}", "--no-pager", "-o", "short-unix"],
                     capture_output=True, text=True).stdout
pnl, last, resets = [], None, 0
for line in out.splitlines():
    if "reset ok" in line:
        resets += 1
        last = 10.0
        continue
    m = re.search(r"landed \w+: bought (\d+) .*points ([\d.]+)", line)
    if m:
        pts = float(m.group(2))
        if last is not None:
            pnl.append(pts - last)
        last = pts
pnl = np.array(pnl)
if len(pnl):
    p10 = 10 * pnl.mean()
    se = 10 * pnl.std() / np.sqrt(len(pnl))
    print(f"rounds {len(pnl)}  points now {last:.2f}  resets {resets}  "
          f"P10 = {p10:+.2f} ± {se:.2f}  (total {pnl.sum():+.2f})")
    for w in (50, 150):
        if len(pnl) >= w:
            print(f"  last {w} rounds: P10 {10 * pnl[-w:].mean():+.2f}")

data = Path(a.data)
ends = []
for f in sorted(glob.glob(str(data / "raw/*/*.jsonl")))[-4:]:
    for line in open(f):
        if '"event":"game"' in line[:80] and '"dropping":false' in line:
            d = json.loads(line)
            if d["t"] >= a.since and d["data"].get("last_bucket"):
                ends.append((d["t"], d["data"]["last_bucket"]))
ends.sort()
et = [e[0] for e in ends]
by = {}
for line in open(data / "live/buys.jsonl"):
    b = json.loads(line)
    if b["t"] < a.since or not b["ok"]:
        continue
    e = bisect.bisect_right(et, b["t"])
    if e >= len(ends):
        continue
    by.setdefault(b.get("kind", "main"), []).append((1.0 if ends[e][1] == b["side"] else 0.0) - b["price"])
for k, v in by.items():
    v = np.array(v)
    print(f"  {k}: {len(v)} shares, won-minus-paid {v.mean():+.3f}/share, total {v.sum():+.2f}")

lb = None
f = sorted(glob.glob(str(data / "raw/*/*.jsonl")))[-1]
for line in open(f):
    if "leaderboard" in line[:120]:
        lb = line
if lb:
    g = json.loads(lb)["data"]
    hour = g.get("hour")
    if hour:  # the server stopped sending the last-hour board on 2026-12-03 ~03:00 UTC
        mine = [r for r in hour if r.get("me")]
        print("hourly #5 has %.0f; #10 has %.0f; us: %s" % (
            hour[4]["points"] if len(hour) > 4 else float("nan"), hour[-1]["points"],
            f"#{mine[0]['rank']} with {mine[0]['points']:.1f}" if mine else "not in top 10"))
    me = [r for r in g["around_me"] if r.get("me")]
    if me:
        print(f"overall: #{me[0]['rank']} with {me[0]['points']:.2f}")
