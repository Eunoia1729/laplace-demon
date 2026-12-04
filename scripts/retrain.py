"""The learning loop's 6-hourly job: re-learn the size table, promote it on EunoiaLab, and carry clear
winners over to EunoiaBot.

    sudo .venv/bin/python scripts/retrain.py          # run by the demon-retrain systemd timer

1. Lab. learn_policy.py re-learns the table from EunoiaLab's logged exploration of the last WINDOW hours
   (older decisions weighted down with HALF_LIFE), and scores the re-learned table and every challenger in
   lab/challengers/*.json against lab/policy.json on the same rounds. A winner by Z s.e. replaces
   lab/policy.json, which the running lab trader reloads at its next round.
2. EunoiaBot, while it still runs its hand-built rules ("legacy"). Each retrain compares the lab table's
   IPS value per round with EunoiaBot's actual points change on the same rounds (matched by landing time).
   After STREAK retrains in a row with the table ahead by Z s.e., EunoiaBot's unit is switched to the table
   (data/policy.json, no exploration) and restarted; the old unit is kept next to the repo as eunoiabot.service.legacy.
3. EunoiaBot on the table. A lab table that beats EunoiaBot's table (both scored on the lab's exploration)
   by Z s.e. for STREAK retrains in a row is copied to data/policy.json (reloaded without a restart).
   Rollback: after ROLLBACK_ROUNDS rounds on the table, if EunoiaBot's P10 since the switch is below its
   legacy P10 before the switch by Z s.e., the legacy unit is restored and the switch is barred for BAR_HOURS.

Every step is logged to lab/retrain/log.jsonl.
"""
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LAB, BOTDATA, OUT = ROOT / "lab", ROOT / "data", ROOT / "lab" / "retrain"
PY = str(ROOT / ".venv/bin/python")
UNIT_FILE = Path("/etc/systemd/system/eunoiabot.service")
LEGACY = ROOT.parent / "eunoiabot.service.legacy"
WINDOW, HALF_LIFE, Z, STREAK = 72, 24, 2.0, 3
ROLLBACK_ROUNDS, BAR_HOURS = 1000, 48
TABLE_ARGS = ("--min-cost 0.15 --size 0 --explore --size-table --policy-table data/policy.json --explore-max 8 "
              "--explore-eps 0 --explore-min-gap 0.05 --explore-min-depth 0 --explore-spend 15 "
              "--spend-fraction 0.08 --min-points 30 --max-rate 10")


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)


def note(**kw):
    kw["t"] = time.time()
    with open(OUT / "log.jsonl", "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw))


def landed(unit, since):
    """(landing time, points after) for every round of `unit` since `since`."""
    out = sh("journalctl", "-u", unit, "-o", "short-unix", "--since", f"@{int(since)}", "--no-pager").stdout
    return [(float(m.group(1)), float(m.group(2))) for m in
            re.finditer(r"^([\d.]+) .*landed \w+:.*points ([\d.]+)", out, re.M)]


def bot_rounds(since):
    """EunoiaBot's points change per round, keyed by landing time."""
    ls = landed("eunoiabot", since)
    return [(t, p1 - p0) for (_, p0), (t, p1) in zip(ls, ls[1:])]


def wstat(v, w):
    m = (w * v).sum() / w.sum()
    return 10 * m, 10 * np.sqrt((w ** 2 * (v - m) ** 2).sum()) / w.sum()


def paired(lab_t, lab_v, w, bot):
    """Lab value minus EunoiaBot's actual change on rounds that landed within 2 s of each other."""
    bt = np.array([b[0] for b in bot])
    if not len(bt):
        return None
    i = np.clip(np.searchsorted(bt, lab_t), 1, len(bt) - 1)
    j = np.where(np.abs(bt[i - 1] - lab_t) < np.abs(bt[i] - lab_t), i - 1, i)
    ok = np.abs(bt[j] - lab_t) < 2
    if ok.sum() < 200:
        return None
    # Blocks of 20 matched rounds, since a round's payout can show up in the next round's points line.
    d = np.asarray(lab_v)[ok] - np.array([bot[k][1] for k in j[ok]])
    ww = np.asarray(w)[ok]
    nb = len(d) // 20
    d, ww = d[:nb * 20].reshape(nb, 20).sum(1) / 20, ww[:nb * 20].reshape(nb, 20).mean(1)
    return (*wstat(d, ww), int(ok.sum()))


def bot_is_table():
    return "--size-table" in UNIT_FILE.read_text()


def set_unit(text):
    UNIT_FILE.write_text(text)
    sh("systemctl", "daemon-reload")
    sh("systemctl", "restart", "eunoiabot")


def main():
    OUT.mkdir(exist_ok=True)
    (LAB / "challengers").mkdir(exist_ok=True)
    state_f = OUT / "state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {"streak": 0}
    now = time.time()
    since = max(now - WINDOW * 3600, state.get("data_since", 0))
    (OUT / "j.txt").write_text(sh("journalctl", "-u", "eunoialab", "-o", "short-unix", "--since",
                                  f"@{int(since)}", "--no-pager").stdout)
    if not (LAB / "policy.json").exists():
        shutil.copy(ROOT / "scripts" / "default_policy.json", LAB / "policy.json")
    bot_table = BOTDATA / "policy.json"
    challengers = [str(p) for p in sorted((LAB / "challengers").glob("*.json"))]
    if bot_is_table() and bot_table.exists():
        challengers.append(str(bot_table))
    cmd = [PY, "scripts/learn_policy.py", "--decisions", "lab/live/decisions.jsonl", "--buys", "lab/live/buys.jsonl",
           "--journal", str(OUT / "j.txt"), "--since", str(since), "--current", "lab/policy.json",
           "--half-life", str(HALF_LIFE), "--z", str(Z), "--promote", "--out", str(OUT / "winner.json"),
           "--history", str(OUT / "history.jsonl"), "--export-rounds", str(OUT / "rounds.json")]
    for c in challengers:
        cmd += ["--candidate", c]
    (OUT / "winner.json").unlink(missing_ok=True)
    r = sh(*cmd)
    (OUT / "last_learn.txt").write_text(r.stdout + r.stderr)
    if r.returncode or not (OUT / "rounds.json").exists():
        note(step="learn", ok=False, err=(r.stderr or r.stdout)[-500:])
        return
    summary = json.loads((OUT / "history.jsonl").read_text().splitlines()[-1])
    if (OUT / "winner.json").exists():
        shutil.copy(LAB / "policy.json", OUT / f"lab_policy_{int(now)}.json")
        shutil.copy(OUT / "winner.json", LAB / "policy.json")
        note(step="lab promote", winner=summary["promoted"], gain=summary[summary["promoted"]][1:],
             table=json.loads((OUT / "winner.json").read_text())["table"])
    else:
        note(step="lab keep", current=summary["current"])

    per = json.loads((OUT / "rounds.json").read_text())
    lab_t, w = np.array(per["t"]), np.array(per["w"])
    lab_v = per.get(summary["promoted"]) if summary["promoted"] else per["current"]
    if time.time() < state.get("barred_until", 0):
        note(step="bot", action="barred after a rollback")
    elif not bot_is_table():
        cmp = paired(lab_t, lab_v, w, bot_rounds(since))
        if cmp is None:
            note(step="bot legacy", action="too few matched rounds")
        else:
            ahead = cmp[0] >= Z * cmp[1]
            state["streak"] = state["streak"] + 1 if ahead else 0
            note(step="bot legacy", lab_minus_bot=cmp[:2], n=cmp[2], streak=state["streak"])
            if state["streak"] >= STREAK:
                old = UNIT_FILE.read_text()
                LEGACY.write_text(old)
                ls = bot_rounds(now - 24 * 3600)
                base = wstat(np.array([x[1] for x in ls]), np.ones(len(ls)))
                shutil.copy(LAB / "policy.json", bot_table)
                new = re.sub(r"(ExecStart=\S+ --data data trade --name EunoiaBot --policy \S+).*",
                             lambda m: m.group(1) + " " + TABLE_ARGS, old)
                set_unit(new)
                state.update(streak=0, switched_at=time.time(), legacy_p10=base)
                note(step="bot switch to table", legacy_p10=base, table=json.loads(bot_table.read_text())["table"])
    else:
        ls = bot_rounds(state.get("switched_at", now))
        if state.get("legacy_p10") and len(ls) >= ROLLBACK_ROUNDS:
            p10, se = wstat(np.array([x[1] for x in ls]), np.ones(len(ls)))
            lp, lse = state["legacy_p10"]
            if p10 < lp - Z * np.hypot(se, lse):
                set_unit(LEGACY.read_text())
                state.update(streak=0, barred_until=time.time() + BAR_HOURS * 3600, legacy_p10=None)
                note(step="bot rollback", table_p10=[p10, se], legacy_p10=[lp, lse], rounds=len(ls))
                state_f.write_text(json.dumps(state))
                return
            if len(ls) >= 3 * ROLLBACK_ROUNDS:
                state["legacy_p10"] = None  # the table has held up; stop comparing with the old rules
                note(step="bot table confirmed", table_p10=[p10, se], legacy_p10=[lp, lse])
        lab_tab = json.loads((LAB / "policy.json").read_text())["table"]
        bot_tab = json.loads(bot_table.read_text())["table"]
        if lab_tab == bot_tab:
            state["streak"] = 0
            note(step="bot table", action="same as lab")
        else:
            d = np.array(lab_v) - np.array(per[str(bot_table)])
            m, se = wstat(d, w)
            state["streak"] = state["streak"] + 1 if m >= Z * se else 0
            note(step="bot table", lab_minus_bot=[m, se], streak=state["streak"])
            if state["streak"] >= STREAK:
                shutil.copy(bot_table, OUT / f"bot_policy_{int(now)}.json")
                shutil.copy(LAB / "policy.json", bot_table)
                state["streak"] = 0
                note(step="bot table update", table=lab_tab)
    state_f.write_text(json.dumps(state))


if __name__ == "__main__":
    main()
