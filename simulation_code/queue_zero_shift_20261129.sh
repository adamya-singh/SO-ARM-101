#!/usr/bin/env bash
# Experiment 60 (2026-11-29, notes/zero-shift-20261129.md): joint-zero error on the TRUE start pose. Evaluation only.
# Experiment 51 shifted the readings and commands and left the arm in the true reset pose, so the offset cancelled.
# Here the arm starts where its readings equal the reset pose (true pose off by the offset, camera included), as the
# physical runner produces with wrong zeros. Nine existing checkpoints x three sizes (1.5, 3, 5 degrees), execute 30,
# 30 rollouts per cell; the controls (no offset, readings-only offset) are already on disk with the same draws.
#   rehearsal (2 placements, both checkpoint kinds) -> 27 evaluations -> report -> analysis
# The jobs go to the FRONT of the queue (about an hour and a quarter in all); --back leaves them at the end.
# --rerun (2026-11-29): the first scoring disqualified episodes whose TRUE shoulder started below the floor (the scorer's
# floor check had stayed in the true frame; see the note's Correction). After that fix the same 27 evaluations are run
# again into evals_floorfix/ (report_floorfix.json); the first results stay in evals/ and report.json.
#   simulation_code/queue_zero_shift_20261129.sh [--dry-run] [--back] [--rerun]
set -euo pipefail
ROOT=/home/win10ubuntu/projects/SO-ARM-101
PY=/home/win10ubuntu/miniforge3/envs/lerobot/bin/python
ENVV="env PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONPATH=$ROOT/src:/home/win10ubuntu/projects/lerobot-fork/src"
E=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/experiments
TREL=artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/zero_shift_20261129
T=$ROOT/$TREL
LIFT=$ROOT/simulation_code/model/bench_pick_replace_v1_so101_servo_lift100/scene_bench_pick_replace_v1.xml
REL30=$ROOT/simulation_code/model/bench_pick_replace_v1_so101_servo_lift100_rel30/scene_bench_pick_replace_v1.xml
HS101=$E/so101_benchmark_20261106/so101/cap4800/heldout_suite.path
LOG=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/QUEUE_LOG.txt
NOTE=notes/zero-shift-20261129.md
PREDICTIONS=notes/zero-shift-20261129-predictions.json
EXPERIMENT=60
DRY=0; FRONT=1; RERUN=0
for a in "$@"; do case $a in --dry-run) DRY=1 ;; --back) FRONT=0 ;; --rerun) RERUN=1 ;; *) echo "unknown argument $a" >&2; exit 2 ;; esac; done
# First run: labels zs-, evals/, rehearsal/, report.json. Rerun after the floor-check fix: zsf-, evals_floorfix/,
# rehearsal/floorfix/ (eval_policy's --limit needs a directory named 'rehearsal'), report_floorfix.json.
if [ $RERUN = 1 ]; then
  PFX=zsf; EVALS=evals_floorfix; REHDIR=$T/rehearsal/floorfix; MARK=$T/rehearsal_floorfix_passed
  REPORT_ARGS="--evals evals_floorfix --out report_floorfix.json --teacher-ceiling 27 27 27 27 26"; WHAT="zero-shift start pose (experiment 60) RERUN after the floor-check fix"
else
  PFX=zs; EVALS=evals; REHDIR=$T/rehearsal; MARK=$T/rehearsal_passed
  REPORT_ARGS=""; WHAT="zero-shift start pose (experiment 60)"
fi
IDS=()
q() {   # q <label> [-D id] -- command...
  local label=$1; shift
  local dep=()
  if [ "$1" = "-D" ]; then [ -n "$2" ] && dep=(-D "$2"); shift 2; fi
  if [ $DRY = 1 ]; then echo "tsp -L $label ${dep[*]} $*" >&2; echo 0; return; fi
  tsp -L "$label" "${dep[@]}" "$@"
}
for f in "$ROOT/$NOTE" "$ROOT/$PREDICTIONS" "$E/high_lift_20261112/act_ft/model/act.pt" "$LIFT" "$REL30"; do
  [ -f "$f" ] || { echo "missing: $f" >&2; exit 1; }
done
mkdir -p "$T"
ckpt() { if [ "$1" = lift_act_ft ]; then echo "$E/high_lift_20261112/act_ft/model/act.pt"; else echo "$E/offset_prevcmd_20261118/$1/model/act.pt"; fi; }
scene() { if [ "$1" = lift_act_ft ]; then echo "$LIFT"; else echo "$REL30"; fi; }
POLICIES=(lift_act_ft base_s202 base_s101 off_s202 off_s101 prev_s202 prev_s101 offprev_s202 offprev_s101)
for pol in "${POLICIES[@]}"; do [ -f "$(ckpt $pol)" ] || { echo "missing checkpoint: $(ckpt $pol)" >&2; exit 1; }; done

# Rehearsal: the plain checkpoint and a previous-commands checkpoint, two placements each, under the 3 degree regime.
REH=$(q $PFX-rehearsal bash -c "set -e; rm -rf $REHDIR; for pol in lift_act_ft offprev_s202; do \
  if [ \$pol = lift_act_ft ]; then c=$(ckpt lift_act_ft); s=$LIFT; else c=$(ckpt offprev_s202); s=$REL30; fi; \
  $ENVV $PY -u $ROOT/tools/eval_policy.py --kind vla --checkpoint \$c --scene \$s --suite $HS101 --physics real_like_zero_shift_3deg_v1 \
    --execute 30 --limit 2 --output-dir $REHDIR/\$pol; done; touch $MARK")
IDS+=("$REH")
for pol in "${POLICIES[@]}"; do
  for dose in 3deg 5deg 1p5deg; do
    out=$T/$EVALS/${pol}_exec30__servo_real_like_zero_shift_${dose}_v1
    [ -f "$out/result.json" ] && continue
    IDS+=("$(q "$PFX-eval-$pol-$dose" -D "$REH" $ENVV $PY -u $ROOT/tools/eval_policy.py --kind vla --checkpoint "$(ckpt $pol)" \
      --scene "$(scene $pol)" --suite $HS101 --physics real_like_zero_shift_${dose}_v1 --execute 30 --output-dir $out)")
  done
done
REPORT=$(q $PFX-report $ENVV $PY -u $ROOT/tools/zero_shift_report.py --dir $T $REPORT_ARGS)     # no dependency: it reports what exists
IDS+=("$REPORT")
ANALYSIS=$(q analysis bash $ROOT/tools/queue_analysis.sh --experiment $EXPERIMENT --note $NOTE --dir $TREL --predictions $PREDICTIONS \
  --jobs "${IDS[0]}-$REPORT")
IDS+=("$ANALYSIS")
if [ $DRY = 0 ] && [ $FRONT = 1 ]; then   # -u puts one job next; done last-to-first the block keeps its order
  for ((i=${#IDS[@]}-1; i>=0; i--)); do tsp -u "${IDS[$i]}"; done
fi
MSG="$WHAT queued$([ $FRONT = 1 ] && echo ' at the front'): rehearsal $REH, $(( ${#IDS[@]} - 3 )) evals, report $REPORT, analysis $ANALYSIS"
if [ $DRY = 1 ]; then echo "(dry run) $MSG"; else echo "[$(date '+%F %T')] $MSG" | tee -a "$LOG"; fi
