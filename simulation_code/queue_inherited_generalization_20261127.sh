#!/usr/bin/env bash
# Is generalization inherited? (2026-11-27, notes/inherited-generalization-20261127.md)
# Hypothesis: a skill built on another works wherever the one underneath works. Here the lower skill A is "bring the open
# jaws around the cube" (actions 0..249 of a demonstration) and the higher skill B is the whole pick-and-replace. One ACT
# is given A across servo strengths (cheap, broad) and B on stiff servos only (expensive, narrow), then the whole task is
# measured on the measured soft-servo scene, where it never saw a grasp, a lift or a set-down.
#   test      2,400 whole demonstrations, stiff servos + 4,800 approach-only, physics-v2 servo strengths   seeds 202, 101
#   control   2,400 whole demonstrations, stiff servos + 4,800 approach-only, stiff servos                 seeds 202, 101
#   test_all  7,200 whole, stiff + 7,143 approach-only, physics v2 (every placement there is; one seed, not in the decision)
#   floor / ceiling: the existing baseline and physics-v2 ACT (feature_probes_20261118 cells)
# Each trainer is one tsp job and its evaluation cells another that depends on it; a rehearsal gates all of them.
# Resumable: finished trainers and finished cells are not run again.
#   simulation_code/queue_inherited_generalization_20261127.sh [--dry-run]
#   simulation_code/queue_inherited_generalization_20261127.sh --stage <rehearsal|cells NAME|report>
set -uo pipefail
ROOT=/home/win10ubuntu/projects/SO-ARM-101
PY=/home/win10ubuntu/miniforge3/envs/lerobot/bin/python
ENVV="env PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONPATH=$ROOT/src:/home/win10ubuntu/projects/lerobot-fork/src"
E=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/experiments
T=$E/inherited_generalization_20261127
PT=$E/feature_probes_20261118                 # the 100-placement suite, the plans and the floor / ceiling / teacher cells
LOG=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/QUEUE_LOG.txt
SELF=$ROOT/simulation_code/queue_inherited_generalization_20261127.sh
NOTE=notes/inherited-generalization-20261127.md
EXPERIMENT=58
TOOL="$ENVV $PY -u $ROOT/tools/feature_probes.py"
TRAIN="$ENVV $PY -u $ROOT/tools/vla_finetune.py --model act"
REPORT="$ENVV $PY -u $ROOT/tools/inherited_generalization_report.py --root $T --probe-root $PT"
TRANCHE=inherited-generalization-20261127
ACT_ARGS=$($PY -c "import json; print(json.load(open('$E/retry_tranche_20261004/budget.json'))['act_ft_args'])")
scene() { echo "$ROOT/simulation_code/model/bench_pick_replace_v1_$1/scene_bench_pick_replace_v1.xml"; }
N24=$E/so101_benchmark_20261106/so101/cap2400   # stiff (nominal SO-101) servos, 2,400 placements, a frame every 18 actions
N48=$E/so101_benchmark_20261106/so101/cap4800   # stiff servos, 4,800 other placements, a frame every 30 actions
VCAP=$E/physics_v2_20261108/capture7200         # physics v2: servo strength drawn per episode, soft to stiff; a frame every 30
CUT=250                                         # probes.CLOSURE_STEP: the row just before the jaws close on the cube

FAILED=0
cell() {  # cell <root> <cell name> <checkpoint> <execute> <scene> [extra args...]
  local root=$1 name=$2 ckpt=$3 exec=$4 sc=$5; shift 5
  $TOOL run --kind vla --checkpoint "$ckpt" --execute "$exec" --scene "$(scene $sc)" --plan "$PT/plans/$sc.json" \
    --workers 10 --output-dir "$root/cells/${name}__$sc" --probes swap_elbow "$@" || { echo "CELL FAILED ${name}__$sc" >&2; FAILED=1; }
}

stage() {
  case $1 in
    rehearsal)   # the cut-off loader, the masked loss and the report, end to end, on a few steps and 3 placements
      R=$T/rehearsal; rm -rf "$R"
      $TRAIN --scene "$(scene so101)" --output-dir "$R/train" --data-dirs $N24 $VCAP --episode-limits 40 40 --cut-actions 0 $CUT \
        --rehearsal --rollout-limit 1 --execs 30 --tranche $TRANCHE $ACT_ARGS --steps 40 --eval-every 40 || exit 1
      for sc in so101 so101_servo; do cell "$R" test_s202_exec30 "$R/train/model/act.pt" 30 $sc --limit 3; done
      [ $FAILED = 0 ] && { $ENVV $PY -u $ROOT/tools/inherited_generalization_report.py --root "$R" --probe-root "$PT" || FAILED=1; } ;;
    cells)       # cells <run name>: the 100 placements on both scenes at both replanning intervals
      name=$2; ckpt=$T/$name/model/act.pt
      [ -f "$ckpt" ] || { echo "no checkpoint for $name" >&2; exit 1; }
      for x in 30 90; do
        tag=$name; [ $x = 30 ] && tag=${name}_exec30
        for sc in so101_servo so101; do cell "$T" $tag "$ckpt" $x $sc; done
      done
      $REPORT || FAILED=1 ;;
    report) $REPORT || FAILED=1 ;;
    *) echo "unknown stage $1" >&2; exit 2 ;;
  esac
  exit $FAILED
}

if [ "${1:-}" = "--stage" ]; then shift; stage "$@"; fi
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
for f in "$N24/train_manifest.path" "$N48/train_manifest.path" "$VCAP/train_manifest.path" "$PT/plans/so101.json" "$PT/plans/so101_servo.json" \
         "$PT/cells/teacher__so101/trace_control.npz" "$PT/cells/teacher__so101_servo/trace_control.npz" "$ROOT/$NOTE"; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done
q() {   # q <label> [-D id] command...
  local label=$1; shift
  local dep=()
  if [ "$1" = "-D" ]; then [ -n "$2" ] && dep=(-D "$2"); shift 2; fi
  if [ $DRY = 1 ]; then echo "tsp -L $label ${dep[*]} $*" >&2; echo 0; return; fi
  tsp -L "$label" "${dep[@]}" "$@"
}
mkdir -p "$T"
JOBS=()
run() {   # run <name> <trainer args...>: the trainer (unless it finished) and then its cells
  local name=$1; shift
  local j=$GATE
  [ -f "$T/$name/result.json" ] || j=$(q "ig-train-$name" -D "$GATE" $TRAIN --scene "$(scene so101)" --output-dir "$T/$name" --run-name "ig-$name" \
                                         --tranche $TRANCHE $ACT_ARGS --execs 30 "$@")
  JOBS+=("$name:$j/$(q "ig-cells-$name" -D "$j" bash "$SELF" --stage cells "$name")")
}
GATE=$(q ig-rehearsal bash "$SELF" --stage rehearsal)
for seed in 202 101; do
  run test_s$seed    --data-dirs $N24 $VCAP --episode-limits 0 4800 --cut-actions 0 $CUT --seed $seed
  run control_s$seed --data-dirs $N24 $N48  --episode-limits 0 4800 --cut-actions 0 $CUT --seed $seed
done
run test_all_s202 --data-dirs $N48 $N24 $VCAP --cut-actions 0 0 $CUT --seed 202
LAST=$(q ig-report bash "$SELF" --stage report)
ANALYSIS=$(q analysis bash "$ROOT/tools/queue_analysis.sh" --experiment $EXPERIMENT --note $NOTE --dir "$T" --jobs "$GATE-$LAST")
MSG="inherited-generalization test queued: rehearsal gate $GATE, ${#JOBS[@]} trainers with cells (${JOBS[0]} .. ${JOBS[-1]}), report $LAST, analysis $ANALYSIS"
if [ $DRY = 1 ]; then echo "(dry run) $MSG"; else echo "[$(date '+%F %T')] $MSG" | tee -a "$LOG"; fi
