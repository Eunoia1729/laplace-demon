"""Flow-taking A/B in the lab (run L7): compare the points change of rounds that traded flow with rounds that didn't.

    journalctl -u eunoialab -o cat --since ... -g landed > x.txt   (on the VM; then copy it off)
    python scripts/flow_ab.py x.txt

Each landed line carries "flow <on> <shares>". A round's payout can land in the next line's points, so the
change is credited to the round both ways (same line and next line); the two should agree.
"""
import re
import sys

import numpy as np

rows = []
for line in open(sys.argv[1]):
    m = re.search(r"round (\d+) landed \w+:.*points ([\d.]+); flow (\d) (\d+) ?([\d.]+|None)? ?(\d+|None)?", line)
    if m:
        rows.append((int(m.group(1)), float(m.group(2)), int(m.group(3)), int(m.group(4)), f"{m.group(5)} cap {m.group(6)}"))
for shift, name in ((0, "same line"), (1, "next line")):
    d = {0: [], 1: []}
    for a, b in zip(rows, rows[1 + shift:]):
        prev, cur = a, rows[rows.index(a) + 1]
        if cur[0] != prev[0] + 1 or b[0] != prev[0] + 1 + shift:  # a restart in between
            continue
        d[cur[2]].append(rows[rows.index(a) + 1 + shift][1] - rows[rows.index(a) + shift][1])
    on, off = np.array(d[1]), np.array(d[0])
    if len(on) > 1 and len(off) > 1:
        diff = on.mean() - off.mean()
        se = np.hypot(on.std(ddof=1) / np.sqrt(len(on)), off.std(ddof=1) / np.sqrt(len(off)))
        print(f"{name}: flow rounds {on.mean():+.3f} (n={len(on)}), others {off.mean():+.3f} (n={len(off)}); "
              f"difference {diff:+.3f} +- {se:.3f} per round ({diff / se:+.1f} se)")
for g in sorted({r[4] for r in rows if r[2] and "None" not in r[4]}):
    on = [rows[i + 1][1] - rows[i][1] for i in range(len(rows) - 1)
          if rows[i + 1][0] == rows[i][0] + 1 and rows[i + 1][2] and rows[i + 1][4] == g]
    sh = [r[3] for r in rows if r[2] and r[4] == g]
    print(f"  gap {g}: {np.mean(on):+.3f} +- {np.std(on, ddof=1) / np.sqrt(len(on)):.3f} per round (n={len(on)}), {np.mean(sh):.1f} flow shares")
print("flow shares per flow round:", np.mean([r[3] for r in rows if r[2]]) if any(r[2] for r in rows) else 0)
