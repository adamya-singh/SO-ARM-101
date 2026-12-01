#!/usr/bin/env bash
# Experiment 70: never leave the arm holding a loaded pose. Every 30 s: if torque is on and nothing has moved or
# been recorded for IDLE seconds (jog_log.jsonl untouched), or any servo is at 50 C, drive to the rest pose and cut torque.
#   tools/level_watchdog.sh [idle seconds, default 300] [lifetime seconds, default 7200]
ROOT=/home/win10ubuntu/projects/SO-ARM-101; cd "$ROOT" || exit 2
export PYTHONNOUSERSITE=1 PYTHONPATH=src:/home/win10ubuntu/projects/lerobot-fork/src
PY=/home/win10ubuntu/miniforge3/envs/lerobot/bin/python
LOG=artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/level_check_20261130/jog_log.jsonl
IDLE=${1:-300}; LIFE=${2:-7200}; START=$(date +%s)
while [ $(( $(date +%s) - START )) -lt "$LIFE" ]; do
  sleep 30
  pgrep -f "level_jog.py|level_seek.sh|level_check.py" >/dev/null && continue     # something is using the bus
  s=$(timeout 30 $PY tools/level_jog.py status 2>/dev/null | tail -1 | python3 -c "
import sys, json
try:
    d = json.loads(sys.stdin.read()); print(int(d['torque_on']), max(d['temperature_c'].values()))
except Exception:
    print('X X')")
  set -- $s
  [ "$1" = 1 ] || continue
  age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
  if [ "$age" -gt "$IDLE" ] || [ "$2" -ge 50 ]; then
    echo "[$(date '+%F %T')] parking: idle ${age}s, hottest servo $2 C"
    timeout 90 $PY tools/level_jog.py --strong goto --step rest 2>&1 | tail -1 | cut -c1-200
    timeout 30 $PY tools/torque_off.py 2>&1 | tail -1 | cut -c1-200
  fi
done
