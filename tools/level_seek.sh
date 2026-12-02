#!/usr/bin/env bash
# Experiment 70: jog one joint until the tilt of its link reaches a target, then stop. Since 2026-12-02 the tilt is the
# TRUE one (tools/level_jog.py status reports angles under the corrected joint map measured_20261201_so101).
#   tools/level_seek.sh <shoulder_lift|elbow_flex|wrist_flex> <target tilt of that joint's link, deg> [max jogs] [tolerance]
# Stops at once, sending nothing more, on: a failed read, torque off on any servo, a refused jog, shoulder load over 650, any servo at 50 C.
set -u
ROOT=/home/win10ubuntu/projects/SO-ARM-101; cd "$ROOT" || exit 2
export PYTHONNOUSERSITE=1 PYTHONPATH=src:/home/win10ubuntu/projects/lerobot-fork/src
PY=/home/win10ubuntu/miniforge3/envs/lerobot/bin/python
JOINT=${1:?joint}; TARGET=${2:?target}; MAX=${3:-16}
TOL=${4:-0.35}
case $JOINT in shoulder_lift) N=1 ;; elbow_flex) N=2 ;; wrist_flex) N=3 ;; *) echo "STOP unknown joint"; exit 2 ;; esac
for i in $(seq 1 "$MAX"); do
  s=$(timeout 30 $PY tools/level_jog.py status 2>/dev/null | tail -1 | python3 -c "
import sys, json
try:
    d = json.loads(sys.stdin.read()); q = d['measured_qpos_deg']
    print(round(-sum(q[1:$N + 1]), 2), int(d['torque_on']), abs(d['load']['shoulder_lift']), round(q[1], 1), max(d['temperature_c'].values()))
except Exception:
    print('X')")
  set -- $s
  [ "${1:-X}" = X ] && { echo "STOP: the arm could not be read; nothing more sent"; exit 3; }
  [ "$2" = 1 ] || { echo "STOP: torque is off on a servo; nothing more sent"; exit 3; }
  [ "$3" -le 650 ] || { echo "STOP: shoulder load $3 of 1000 (tilt $1, lift $4); nothing more sent"; exit 4; }
  [ "$5" -lt 50 ] || { echo "STOP: a servo is at $5 C; nothing more sent, park the arm"; exit 4; }
  j=$(python3 -c "r = $1 - ($TARGET); print('done' if abs(r) < $TOL else round(max(-3, min(3, r)), 2))")
  echo "tilt $1 lift $4 shoulder-load $3 hottest $5 C -> jog $j"
  [ "$j" = done ] && exit 0
  r=$(timeout 60 $PY tools/level_jog.py --strong jog --joint "$JOINT" --deg "$j" 2>/dev/null | tail -1 | python3 -c "
import sys, json
try: print(json.loads(sys.stdin.read()).get('refused') or '')
except Exception: print('no answer from the jog')")
  [ -n "$r" ] && { echo "STOP: $r"; exit 3; }
done
echo "STOP: not there after $MAX jogs"; exit 5
