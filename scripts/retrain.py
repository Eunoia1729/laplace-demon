"""The learning loop's job, run every 30 minutes: propose tables, test them as data comes in, and promote a
winner the moment the evidence is decisive, on EunoiaLab and on EunoiaBot.

    sudo .venv/bin/python scripts/retrain.py          # run by the demon-retrain systemd timer

Values come from learn_policy.py's doubly robust estimator over EunoiaLab's logged exploration.

1. Challenger. With none under test, the table is re-learned from the last WINDOW hours (older decisions
   weighted down with HALF_LIFE); if that changes any cell, the new table is frozen as the challenger. A JSON
   dropped into lab/challengers/ (a GRPO run, say) is taken up the same way.
2. Test. The challenger is scored against lab/policy.json on rounds after it was frozen only, so it is never
   judged on the data that picked it. The test is sequential with an anytime-valid boundary (a normal-mixture
   confidence sequence, ALPHA = 0.05): it can be checked every run and stops as soon as the difference is
   clearly positive (promote: lab/policy.json, reloaded by the trader at its next round, and EunoiaBot's
   table too once it runs one) or clearly negative (reject), or after MAX_TEST_HOURS.
3. EunoiaBot, while on its hand-built rules. The lab table's per-round value is paired with EunoiaBot's
   actual points change on the same rounds (blocks of 20 rounds, matched by landing time) in the same kind of
   sequential test. When the table is clearly ahead, EunoiaBot's unit is switched to the table (data/policy.json,
   no exploration) and restarted; the old unit is kept next to the repo as eunoiabot.service.legacy.
   Rollback: after ROLLBACK_ROUNDS rounds on the table, if EunoiaBot's P10 since the switch is below its legacy
   P10 by 2 s.e., the legacy unit comes back and the switch is barred for BAR_HOURS.

Every step is logged to lab/retrain/log.jsonl; state is in lab/retrain/state.json.
"""
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn_policy as lp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LAB, BOTDATA, OUT = ROOT / "lab", ROOT / "data", ROOT / "lab" / "retrain"
UNIT_FILE = Path("/etc/systemd/system/eunoiabot.service")
LEGACY = ROOT.parent / "eunoiabot.service.legacy"
PRE_FORECAST = ROOT.parent / "eunoiabot.service.preforecast"
LAB_DROPIN = Path("/etc/systemd/system/eunoialab.service.d/experiment.conf")
WINDOW, HALF_LIFE, ALPHA, MAX_TEST_HOURS = 24, 24, 0.05, 48
ROLLBACK_ROUNDS, BAR_HOURS = 1000, 48
TABLE_ARGS = ("--min-cost 0.15 --size 0 --explore --size-table --policy-table data/policy.json --explore-max 10 "
              "--explore-eps 0 --explore-min-gap 0.05 --explore-min-depth 0 --explore-spend 0 "
              "--spend-fraction 0.08 --min-points 30 --max-rate 10")


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)


def note(**kw):
    kw["t"] = round(time.time(), 1)
    with open(OUT / "log.jsonl", "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw))


def landed_lines(unit, since):
    # -g filters inside journalctl: the unfiltered output of a day of trading is too much for the job's memory cap
    out = sh("journalctl", "-u", unit, "-o", "short-unix", "--since", f"@{int(since)}", "--no-pager", "-g", " landed ").stdout
    return [line for line in out.splitlines() if " landed " in line]


def bot_rounds(since):
    """EunoiaBot's points change per round, keyed by landing time."""
    ls = [(float(m.group(1)), float(m.group(2))) for m in
          (re.match(r"([\d.]+) .*landed \w+:.*points ([\d.]+)", x) for x in landed_lines("eunoiabot", since)) if m]
    return [(t, p1 - p0) for (_, p0), (t, p1) in zip(ls, ls[1:])]


def sequential(x):
    """Anytime-valid test of mean(x) against 0: +1 clearly above, -1 clearly below, 0 undecided.
    Normal-mixture confidence sequence on the running sum, tuned to decide around 500 observations."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 30:
        return 0, np.nan, np.nan
    var = x.var(ddof=1) or 1e-9
    v, rho = n * var, 500 * var
    radius = np.sqrt((v + rho) * (2 * np.log(1 / ALPHA) + np.log((v + rho) / rho)))
    s = x.sum()
    return (1 if s - radius > 0 else -1 if s + radius < 0 else 0), (s - radius) / n, (s + radius) / n


def paired_blocks(lab_t, lab_v, bot):
    """Lab value minus EunoiaBot's actual change on rounds landing within 2 s of each other, in blocks of 20
    rounds (a round's payout can show up in the next round's points line)."""
    bt = np.array([b[0] for b in bot])
    if len(bt) < 2 or not len(lab_t):
        return np.array([])
    i = np.clip(np.searchsorted(bt, lab_t), 1, len(bt) - 1)
    j = np.where(np.abs(bt[i - 1] - lab_t) < np.abs(bt[i] - lab_t), i - 1, i)
    ok = np.abs(bt[j] - lab_t) < 2
    d = np.asarray(lab_v)[ok] - np.array([bot[k][1] for k in j[ok]])
    nb = len(d) // 20
    return d[:nb * 20].reshape(nb, 20).mean(1)


def read_table(path):
    pf = json.loads(Path(path).read_text())
    tab = pf["table"]
    tab = {k: [list(r) for r in v] for k, v in tab.items()} if isinstance(tab, dict) else [list(r) for r in tab]
    return tuple(pf["depths"]), tuple(pf["gaps"]), tab


def write_table(path, depths, gaps, table):
    Path(path).write_text(json.dumps({"depths": list(depths), "gaps": list(gaps), "table": table}) + "\n")


def strategy(unit_text):
    """The strategy flags that the lab may carry over to EunoiaBot, as a canonical string."""
    fc = re.search(r"--forecast (\w+)", unit_text)
    flags = [f"--forecast {fc.group(1) if fc else 'ensemble'}"]
    if "--react-price" in unit_text:
        flags.append("--react-price")
    if "--flow-table" in unit_text:
        flags.append("--flow-table")
    return " ".join(flags)


def bot_view(table):
    """What EunoiaBot gets: the per-source tables (game, price, flow) only if it decides on price events or sizes
    flow by table (its trader then runs code that reads them); otherwise just the game-event table."""
    unit = UNIT_FILE.read_text()
    if isinstance(table, dict) and "--react-price" not in unit and "--flow-table" not in unit:
        return table["game"]
    return table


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
    state = json.loads(state_f.read_text()) if state_f.exists() else {}
    now = time.time()
    since = now - WINDOW * 3600
    state.setdefault("bot_test_since", since)
    (OUT / "j.txt").write_text("\n".join(landed_lines("eunoialab", since)) + "\n")
    if not (LAB / "policy.json").exists():
        shutil.copy(ROOT / "scripts" / "default_policy.json", LAB / "policy.json")
    depths, gaps, champ = read_table(LAB / "policy.json")
    rows = lp.load(str(LAB / "live/decisions.jsonl"), str(LAB / "live/buys.jsonl"), str(OUT / "j.txt"), since)
    if not rows:
        note(step="learn", action="no exploration data in the window")
        state_f.write_text(json.dumps(state))
        return
    tmax = max(r["t"] for r in rows)
    for r in rows:
        r["tw"] = 0.5 ** ((tmax - r["t"]) / 3600 / HALF_LIFE)
    model = lp.Model(rows)

    # 1-2. challenger test
    ch = state.get("challenger")
    if ch:
        test = [dict(r, tw=1.0) for r in rows if r["t"] >= ch["since"]]
        d = lp.diff(test, model, ch["table"], champ, depths, gaps)[0] if test else np.array([])
        verdict, lo, hi = sequential(d)
        info = dict(source=ch["source"], rounds=len(d), lo_p10=round(10 * lo, 3), hi_p10=round(10 * hi, 3))
        if verdict > 0:
            shutil.copy(LAB / "policy.json", OUT / f"lab_policy_{int(now)}.json")
            write_table(LAB / "policy.json", depths, gaps, ch["table"])
            champ = ch["table"]
            note(step="challenger promoted", table=champ, **info)
            if bot_is_table():
                shutil.copy(BOTDATA / "policy.json", OUT / f"bot_policy_{int(now)}.json")
                write_table(BOTDATA / "policy.json", depths, gaps, bot_view(champ))
                note(step="bot table updated", table=champ)
                cap = re.search(r"--explore-max (\d+)", UNIT_FILE.read_text())
                if cap and max(map(max, lp.for_src(champ, "game"))) > int(cap.group(1)):
                    set_unit(UNIT_FILE.read_text().replace(cap.group(0), "--explore-max 10"))
                    note(step="bot share cap raised to 10")
            ch = None
        elif verdict < 0 or now - ch["since"] > MAX_TEST_HOURS * 3600:
            note(step="challenger rejected" if verdict < 0 else "challenger expired", **info)
            ch = None
        else:
            note(step="challenger under test", **info)
    if ch is None:
        new = lp.relearn(rows, model, champ, depths, gaps)
        fresh = [p for p in sorted((LAB / "challengers").glob("*.json")) if p.name not in state.get("seen", [])]
        if new != champ:
            ch = dict(table=new, since=now, source="relearned")
        elif fresh:
            state.setdefault("seen", []).append(fresh[0].name)
            ch = dict(table=read_table(fresh[0])[2], since=now, source=fresh[0].name)
        if ch:
            note(step="challenger frozen", source=ch["source"], table=ch["table"], current=champ)
    state["challenger"] = ch

    # 3. EunoiaBot
    if now < state.get("barred_until", 0):
        note(step="bot", action="barred after a rollback")
    elif not bot_is_table():
        test = [dict(r, tw=1.0) for r in rows if r["t"] >= state["bot_test_since"]]
        per = lp.per_round(test, model, champ, depths, gaps)
        land = {r["rnd"]: r["land_t"] for r in test}
        keys = sorted(per)
        blocks = paired_blocks(np.array([land[k] for k in keys]), np.array([per[k][0] for k in keys]),
                               bot_rounds(state["bot_test_since"]))
        verdict, lo, hi = sequential(blocks)
        info = dict(blocks=len(blocks), lo_p10=round(10 * lo, 3), hi_p10=round(10 * hi, 3),
                    mean_p10=round(10 * blocks.mean(), 3) if len(blocks) else None)
        if verdict > 0:
            old = UNIT_FILE.read_text()
            LEGACY.write_text(old)
            ls = bot_rounds(now - 24 * 3600)
            base = lp.wstat([x[1] for x in ls], np.ones(len(ls)))
            write_table(BOTDATA / "policy.json", depths, gaps, bot_view(champ))
            new_unit = re.sub(r"(ExecStart=\S+ --data data trade --name EunoiaBot --policy \S+).*",
                              lambda m: m.group(1) + " " + TABLE_ARGS, old)
            set_unit(new_unit)
            state.update(switched_at=now, legacy_p10=list(base))
            note(step="bot switched to the table", legacy_p10=base, table=champ, **info)
        elif verdict < 0:
            state["bot_test_since"] = now
            note(step="bot legacy test: table clearly behind; test restarted", **info)
        else:
            note(step="bot legacy test", **info)
    elif state.get("legacy_p10"):
        ls = bot_rounds(state.get("switched_at", now))
        if len(ls) >= ROLLBACK_ROUNDS:
            p10, se = lp.wstat([x[1] for x in ls], np.ones(len(ls)))
            lp10, lse = state["legacy_p10"]
            if p10 < lp10 - 2 * np.hypot(se, lse):
                set_unit(LEGACY.read_text())
                state.update(barred_until=now + BAR_HOURS * 3600, legacy_p10=None, bot_test_since=now)
                note(step="bot rolled back to legacy", table_p10=[p10, se], legacy_p10=[lp10, lse], rounds=len(ls))
            elif len(ls) >= 3 * ROLLBACK_ROUNDS:
                state["legacy_p10"] = None
                note(step="bot table confirmed", table_p10=[p10, se], legacy_p10=[lp10, lse])

    # 4. Strategy flags (forecast, reacting to price events): when the lab runs flags EunoiaBot doesn't (both
    # on the table), pair the lab table's per-round value with EunoiaBot's actual change, and move EunoiaBot
    # over to the lab's flags once the lab is clearly ahead.
    lab_fc = strategy(LAB_DROPIN.read_text() if LAB_DROPIN.exists() else "")
    bot_fc = strategy(UNIT_FILE.read_text())
    if bot_is_table() and lab_fc != bot_fc and now >= state.get("fc_barred_until", 0):
        if state.get("fc_test", {}).get("kind") != lab_fc:
            state["fc_test"] = {"kind": lab_fc, "since": now}
        since_fc = state["fc_test"]["since"]
        test = [dict(r, tw=1.0) for r in rows if r["t"] >= since_fc]
        per = lp.per_round(test, model, champ, depths, gaps)
        land = {r["rnd"]: r["land_t"] for r in test}
        keys = sorted(per)
        blocks = paired_blocks(np.array([land[k] for k in keys]), np.array([per[k][0] for k in keys]),
                               bot_rounds(since_fc))
        verdict, lo, hi = sequential(blocks)
        info = dict(forecast=lab_fc, blocks=len(blocks), lo_p10=round(10 * lo, 3), hi_p10=round(10 * hi, 3),
                    mean_p10=round(10 * blocks.mean(), 3) if len(blocks) else None)
        if verdict > 0:
            old = UNIT_FILE.read_text()
            PRE_FORECAST.write_text(old)
            ls = bot_rounds(since_fc)
            base = lp.wstat([x[1] for x in ls], np.ones(len(ls)))
            new_unit = re.sub(r" --forecast \w+| --react-price| --flow-table", "", old)
            new_unit = re.sub(r"(ExecStart=.*)", lambda m: m.group(1) + " " + lab_fc, new_unit, count=1)
            write_table(BOTDATA / "policy.json", depths, gaps,
                        champ if ("--react-price" in lab_fc or "--flow-table" in lab_fc) else lp.for_src(champ, "game"))
            set_unit(new_unit)
            state.update(fc_switched_at=now, fc_base=list(base))
            note(step="bot forecast switched", base_p10=base, **info)
        elif verdict < 0:
            state["fc_test"] = {"kind": lab_fc, "since": now}
            note(step="forecast test: lab clearly behind; restarted", **info)
        else:
            note(step="forecast test", **info)
    elif state.get("fc_base") and state.get("fc_switched_at"):
        ls = bot_rounds(state["fc_switched_at"])
        if len(ls) >= ROLLBACK_ROUNDS:
            p10, se = lp.wstat([x[1] for x in ls], np.ones(len(ls)))
            bp, bse = state["fc_base"]
            if p10 < bp - 2 * np.hypot(se, bse):
                set_unit(PRE_FORECAST.read_text())
                state.update(fc_barred_until=now + BAR_HOURS * 3600, fc_base=None)
                note(step="bot forecast rolled back", p10=[p10, se], base_p10=[bp, bse])
            elif len(ls) >= 3 * ROLLBACK_ROUNDS:
                state["fc_base"] = None
                note(step="bot forecast confirmed", p10=[p10, se], base_p10=[bp, bse])
    note(step="run done", decisions=len(rows), champion=champ, challenger=bool(state.get("challenger")))
    state_f.write_text(json.dumps(state))


if __name__ == "__main__":
    main()
