"""Run EunoiaLab experiments one after another from a queue, and record each result.

    sudo systemd-run --unit eunoialab-runner --working-directory ~/laplace-demon \
        .venv/bin/python scripts/lab_runner.py

lab/queue.jsonl holds one experiment per line: {"id": "E13", "args": "--size 1 ...", "rounds": 300}
and optionally "abort_below" (stop early if the account falls under that many points) and "duty"
([minutes on, minutes off]: trade only in the first part of each cycle, leaving EunoiaBot hours alone). The
runner points the eunoialab service at BASE + args (a systemd drop-in), restarts it, waits
for that many rounds, then appends the reports to lab/results.jsonl and moves on. With
nothing left to run it stops the service, so EunoiaLab never trades between experiments,
and checks the queue again every minute. Touch lab/runner.pause to hold after the current one;
remove an experiment's line from the queue to stop it within a minute.
"""
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "lab"
QUEUE, RESULTS, PAUSE = LAB / "queue.jsonl", LAB / "results.jsonl", LAB / "runner.pause"
UNIT = "eunoialab"
DROPIN = Path(f"/etc/systemd/system/{UNIT}.service.d/experiment.conf")
PY = ROOT / ".venv/bin/python"
BASE = (f"{ROOT}/.venv/bin/demon --data lab trade --name EunoiaLab --policy data/policy_crowd.npy "
        "--max-rate 10 --min-points 3 --auto-reset")
REPORTS = [
    ["scripts/lab_report.py", "--unit", UNIT, "--data", "lab", "--since", "{t0}"],
    ["scripts/early_check.py", "lab", "{t0}"],
]


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)


def rounds_and_points(t0):
    out = sh("journalctl", "-u", UNIT, "--since", f"@{int(t0)}", "--no-pager", "-o", "cat", "-g", "landed").stdout
    pts = re.findall(r"landed \w+: bought \d+ .*points ([\d.]+)", out)
    return len(pts), (float(pts[-1]) if pts else None)


def pending():
    done = set()
    if RESULTS.exists():
        done = {json.loads(l)["id"] for l in RESULTS.read_text().splitlines() if l.strip()}
    if not QUEUE.exists():
        return None
    for line in QUEUE.read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            if e["id"] not in done:
                return e
    return None


def run(e):
    DROPIN.parent.mkdir(parents=True, exist_ok=True)
    DROPIN.write_text(f"[Service]\nExecStart=\nExecStart={BASE} {e['args']}\n")
    sh("systemctl", "daemon-reload")
    sh("systemctl", "restart", UNIT)
    t0 = time.time()
    status = "done"
    duty = e.get("duty")  # [minutes on, minutes off]: EunoiaLab trades only in the "on" part of each cycle
    while True:
        time.sleep(60)
        if duty:
            on = (time.time() - t0) / 60 % sum(duty) < duty[0]
            active = sh("systemctl", "is-active", UNIT).stdout.strip() == "active"
            if on != active:
                sh("systemctl", "start" if on else "stop", UNIT)
            if not on:
                if not any(l.strip() and json.loads(l)["id"] == e["id"] for l in QUEUE.read_text().splitlines()):
                    status = "removed from the queue"
                    break
                continue
        n, pts = rounds_and_points(t0)
        if n >= e.get("rounds", 300):
            break
        if pts is not None and e.get("abort_below") and pts < e["abort_below"]:
            status = f"aborted at {pts:.2f} points"
            break
        if sh("systemctl", "is-active", UNIT).stdout.strip() != "active":
            status = "service died"
            break
        if not any(l.strip() and json.loads(l)["id"] == e["id"] for l in QUEUE.read_text().splitlines()):
            status = "removed from the queue"
            break
    reports = {}
    # A run taken off the queue was superseded; its reports read the whole run's logs, which is too much
    # memory for the 1 GB VM after a long (permanent) run.
    for cmd in (REPORTS if status != "removed from the queue" else []):
        if (ROOT / cmd[0]).exists():
            r = sh(str(PY), *[c.format(t0=int(t0)) for c in cmd])
            reports[cmd[0]] = (r.stdout + r.stderr)[-3000:]
    with RESULTS.open("a") as f:
        f.write(json.dumps({"id": e["id"], "args": e["args"], "start": t0, "end": time.time(),
                            "rounds": rounds_and_points(t0)[0], "status": status, "reports": reports}) + "\n")


def main():
    while True:
        e = None if PAUSE.exists() else pending()
        if e is None:
            if sh("systemctl", "is-active", UNIT).stdout.strip() == "active":
                sh("systemctl", "stop", UNIT)
            time.sleep(60)
            continue
        run(e)


if __name__ == "__main__":
    main()
