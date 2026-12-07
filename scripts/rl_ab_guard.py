"""Watch EunoiaBot's hourly RL-vs-base test (--rl-alt-hours) and roll it back if RL hours clearly lose.

    sudo .venv/bin/python scripts/rl_ab_guard.py --init --hours 24   # once, when the test starts
    sudo .venv/bin/python scripts/rl_ab_guard.py                     # hourly (timer demon-rl-ab)

EunoiaBot's landed lines carry "mode rl|base". Consecutive rounds of one mode form a block (an hour); a
block's result is the points at its last round minus the points at the previous block's last round. The
current, unfinished block is left out. The previous unit (eunoiabot.service.prerl next to the repo) comes
back when:
  - an RL block loses more than BLOCK_LOSS points,
  - points fall more than TOTAL_LOSS below the start,
  - with MIN_BLOCKS of each mode, RL blocks trail base blocks by more than 2 s.e.,
  - or the test's time is up (then the results are read and a promotion decided by hand).
Every run appends to data/rl_ab/log.jsonl.
"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "data/rl_ab/state.json"
LOG = ROOT / "data/rl_ab/log.jsonl"
UNIT = Path("/etc/systemd/system/eunoiabot.service")
BACKUP = ROOT.parent / "eunoiabot.service.prerl"
ALERTS = ROOT / "alerts.log"
BLOCK_LOSS, TOTAL_LOSS, MIN_BLOCKS = 150.0, 400.0, 4


def landed(since):
    out = subprocess.run(["journalctl", "-u", "eunoiabot", "--since", f"@{int(since)}", "--no-pager", "-o",
                          "short-unix", "-g", "landed"], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        m = re.match(r"([\d.]+) .*points ([\d.]+).*; mode (rl|base)", line)
        if m:
            rows.append((float(m.group(1)), float(m.group(2)), m.group(3)))
    return rows


def blocks(rows):
    out, prev_end = [], rows[0][1] if rows else None
    i = 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and rows[j + 1][2] == rows[i][2]:
            j += 1
        out.append({"mode": rows[i][2], "start": rows[i][0], "end": rows[j][0], "rounds": j - i + 1,
                    "pnl": round(rows[j][1] - prev_end, 2), "done": j + 1 < len(rows)})
        prev_end = rows[j][1]
        i = j + 1
    return [b for b in out if b["done"]]


def rollback(reason, st):
    UNIT.write_text(BACKUP.read_text())
    subprocess.run(["systemctl", "daemon-reload"])
    subprocess.run(["systemctl", "restart", "eunoiabot"])
    st["ended"], st["reason"] = time.time(), reason
    with ALERTS.open("a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} rl test ended: {reason}\n")
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--hours", type=float, default=24)
    a = ap.parse_args()
    STATE.parent.mkdir(parents=True, exist_ok=True)
    if a.init:
        STATE.write_text(json.dumps({"start": time.time(), "end": time.time() + a.hours * 3600}))
        print("test started")
        return
    st = json.loads(STATE.read_text())
    if st.get("ended"):
        return
    rows = landed(st["start"])
    if not rows:
        return
    bl = blocks(rows)
    rl = np.array([b["pnl"] for b in bl if b["mode"] == "rl"])
    base = np.array([b["pnl"] for b in bl if b["mode"] == "base"])
    st.setdefault("start_points", rows[0][1])
    info = {"t": time.time(), "points": rows[-1][1], "rl_blocks": rl.tolist(), "base_blocks": base.tolist()}
    reason = None
    if len(rl) and rl.min() < -BLOCK_LOSS:
        reason = f"an RL hour lost {-rl.min():.0f} points"
    elif rows[-1][1] < st["start_points"] - TOTAL_LOSS:
        reason = f"points fell {st['start_points'] - rows[-1][1]:.0f} below the start"
    elif len(rl) >= MIN_BLOCKS and len(base) >= MIN_BLOCKS:
        se = np.sqrt(rl.var(ddof=1) / len(rl) + base.var(ddof=1) / len(base))
        info["diff"], info["se"] = float(rl.mean() - base.mean()), float(se)
        if rl.mean() < base.mean() - 2 * se:
            reason = f"RL hours trail base hours by {base.mean() - rl.mean():.0f} ± {se:.0f} points an hour"
    if reason is None and time.time() >= st["end"]:
        reason = "test time is up"
    if reason:
        st = rollback(reason, st)
        info["rollback"] = reason
    STATE.write_text(json.dumps(st))
    with LOG.open("a") as f:
        f.write(json.dumps(info) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
