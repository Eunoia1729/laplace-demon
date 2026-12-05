#!/bin/bash
# Health check every 5 minutes (demon-watchdog.timer). Problems go to the journal (tag vm-alert),
# to ~/laplace-demon/alerts.log, and to Cloud Logging (log "vm-alerts"), where an alert policy can
# pick them up. The only action it takes is restarting EunoiaBot when it is running but has stopped
# finishing rounds for 10 minutes (a hung connection); it never changes trading settings.
set -u
ROOT=/home/eunoia-mac/laplace-demon
STATE=/var/lib/demon-watchdog; mkdir -p $STATE
alert() {
  echo "$(date -u +%FT%TZ) $1" >> $ROOT/alerts.log
  logger -t vm-alert -p user.err "$1"
  gcloud logging write vm-alerts "$1" --severity=ERROR --quiet >/dev/null 2>&1 || true
}
if ! systemctl is-active -q eunoiabot; then
  alert "eunoiabot is $(systemctl is-active eunoiabot)"
else
  last=$(journalctl -u eunoiabot --since -10min -o cat -g " landed " --no-pager 2>/dev/null | tail -1)
  up=$(( $(date +%s) - $(date -d "$(systemctl show eunoiabot -p ActiveEnterTimestamp --value)" +%s) ))
  if [ -z "$last" ] && [ $up -gt 600 ]; then
    alert "eunoiabot finished no round in 10 min; restarting it"
    systemctl restart eunoiabot
  else
    pts=$(echo "$last" | grep -o 'points [0-9.]*' | cut -d' ' -f2)
    [ -n "$pts" ] && awk "BEGIN{exit !($pts < 60)}" && alert "eunoiabot points $pts, near the 30-point floor"
  fi
fi
avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
[ "$avail" -lt 80 ] && alert "low memory: ${avail} MB available"
disk=$(df --output=pcent / | tail -1 | tr -dc 0-9)
[ "$disk" -gt 85 ] && alert "disk ${disk}% full"
ooms=$(journalctl -k --since -6min --no-pager 2>/dev/null | grep -c "Killed process")
[ "$ooms" -gt 0 ] && alert "OOM killer ran $ooms time(s): $(journalctl -k --since -6min --no-pager | grep -o 'Killed process [0-9]* ([^)]*)' | tr '\n' ' ')"
failed=$(systemctl --failed --no-legend --plain | awk '{print $1}' | tr '\n' ' ')
if [ -n "$failed" ]; then
  [ "$(cat $STATE/failed 2>/dev/null)" != "$failed" ] && alert "failed units: $failed"
fi
echo "$failed" > $STATE/failed
exit 0
