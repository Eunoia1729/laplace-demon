#!/bin/bash
# Daily disk housekeeping for the 1 GB VM (run by demon-maintain.timer).
#  - raw event logs: keep the last 2 days as files, pack older days into data/archive/, drop packs after 10 days
#  - live decision/buy logs: keep the last 3 days (the retrain job reads 24-48 h)
#  - /tmp leftovers older than a day, journal capped at 100 MB
set -u
ROOT=/home/eunoia-mac/laplace-demon
cd "$ROOT" || exit 1
keep=$(date -u -d "2 days ago" +%F)
for d in data lab; do
  mkdir -p "$d/archive"
  for day in "$d"/raw/20*; do
    [ -d "$day" ] || continue
    name=$(basename "$day")
    [[ "$name" < "$keep" ]] || continue
    nice -n 19 ionice -c3 tar czf "$d/archive/raw-$name.tgz" -C "$d/raw" "$name" && rm -rf "$day"
  done
  find "$d/archive" -name 'raw-*.tgz' -mtime +10 -delete
done
cutoff=$(date -u -d "3 days ago" +%s)
for f in data/live/decisions.jsonl data/live/buys.jsonl lab/live/decisions.jsonl lab/live/buys.jsonl; do
  [ -f "$f" ] || continue
  # The traders append with O_APPEND, so rewriting the file in place is safe; a line written during
  # the copy can be lost, which these logs tolerate.
  nice -n 19 python3 - "$f" "$cutoff" <<'PY'
import sys, os
path, cutoff = sys.argv[1], float(sys.argv[2])
with open(path, "rb") as f:
    f.seek(0, 2); n = f.tell(); lo, hi = 0, n
    while hi - lo > 1 << 16:              # binary search for the first line newer than the cutoff
        m = (lo + hi) // 2; f.seek(m); f.readline(); l = f.readline()
        try: t = float(l.split(b'"t": ')[1].split(b",")[0])
        except Exception: t = 0
        if t < cutoff: lo = m
        else: hi = m
    if lo == 0:
        sys.exit()
    f.seek(lo); f.readline(); tail = f.read()
with open(path, "r+b") as f:
    f.write(tail); f.truncate()
PY
done
find /tmp -maxdepth 1 -type f -user eunoia-mac -mtime +1 -delete
journalctl --vacuum-size=100M >/dev/null 2>&1
echo "maintain: $(df -h / | awk 'NR==2{print $5" disk used"}'), $(du -sh data lab | tr '\n' ' ')"
