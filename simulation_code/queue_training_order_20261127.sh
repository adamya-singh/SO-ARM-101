#!/usr/bin/env bash
# Is it more efficient to train the low skill first? (2026-11-27, notes/training-order-20261127.md)
# Same data as the test policy of experiment 58: A = 4,800 approach-only demonstrations across servo strengths (cheap,
# broad), B = 2,400 whole demonstrations on stiff servos (expensive, narrow). Every arm is one ACT trained for 20,000
# steps in two halves of 10,000, the second half starting from the first half's weights. The arms differ in what each
# half saw:
#   low_first      A        then A + B     seeds 202, 101
#   high_first     B        then A + B     seeds 202, 101
#   mixed          A + B    then A + B     seeds 202, 101
#   low_then_high  A        then B         seeds 202, 101   (extra, not in the decision: is A forgotten without replay?)
#   reference: experiment 58's test policy (A + B, 40,000 steps in one run), read from its folder by the report
# Each trainer is one tsp job, a second half depends on its first half, the evaluation cells on the second half; a
# rehearsal gates all of them. Resumable: finished trainers and finished cells are not run again.
#   simulation_code/queue_training_order_20261127.sh [--dry-run]
#   simulation_code/queue_training_order_20261127.sh --stage <rehearsal|cells NAME|report>
set -uo pipefail
ROOT=/home/win10ubuntu/projects/SO-ARM-101
PY=/home/win10ubuntu/miniforge3/envs/lerobot/bin/python
ENVV="env PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONPATH=$ROOT/src:/home/win10ubuntu/projects/lerobot-fork/src"
E=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/experiments
T=$E/training_order_20261127
PT=$E/feature_probes_20261118                 # the 100-placement suite, the plans and the teacher cells
REF=$E/inherited_generalization_20261127      # experiment 58: its test policy is the 40,000-step reference
LOG=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/QUEUE_LOG.txt
SELF=$ROOT/simulation_code/queue_training_order_20261127.sh
NOTE=notes/training-order-20261127.md
EXPERIMENT=59
TOOL="$ENVV $PY -u $ROOT/tools/feature_probes.py"
TRAIN="$ENVV $PY -u $ROOT/tools/vla_finetune.py --model act"
REPORT="$ENVV $PY -u $ROOT/tools/training_order_report.py --root $T --reference-root $REF --probe-root $PT"
TRANCHE=training-order-20261127
ACT_ARGS=$($PY -c "import json; print(json.load(open('$E/retry_tranche_20261004/budget.json'))['act_ft_args'])")
HALF=10000                                      # steps per half; given after $ACT_ARGS, so it replaces its --steps 40000
scene() { echo "$ROOT/simulation_code/model/bench_pick_replace_v1_$1/scene_bench_pick_replace_v1.xml"; }
N24=$E/so101_benchmark_20261106/so101/cap2400   # B: stiff (nominal SO-101) servos, 2,400 placements, whole demonstrations
VCAP=$E/physics_v2_20261108/capture7200         # A: physics v2, servo strength drawn per episode; the first 4,800, cut off
CUT=250                                         # probes.CLOSURE_STEP: the row just before the jaws close on the cube
A_DATA="--scene $(scene so101_servo) --data-dirs $VCAP --episode-limits 4800 --cut-actions $CUT"
B_DATA="--scene $(scene so101) --data-dirs $N24"
AB_DATA="--scene $(scene so101) --data-dirs $N24 $VCAP --episode-limits 0 4800 --cut-actions 0 $CUT"

FAILED=0
cell() {  # cell <root> <cell name> <checkpoint> <execute> <scene> [extra args...]
  local root=$1 name=$2 ckpt=$3 exec=$4 sc=$5; shift 5
  $TOOL run --kind vla --checkpoint "$ckpt" --execute "$exec" --scene "$(scene $sc)" --plan "$PT/plans/$sc.json" \
    --workers 10 --output-dir "$root/cells/${name}__$sc" --probes swap_elbow "$@" || { echo "CELL FAILED ${name}__$sc" >&2; FAILED=1; }
}

stage() {
  case $1 in
    rehearsal)   # a first half on cut-off data only, a second half started from it, the cells and the report, on a few steps
      R=$T/rehearsal; rm -rf "$R"
      $TRAIN --scene "$(scene so101_servo)" --output-dir "$R/first" --data-dirs $VCAP --episode-limits 40 --cut-actions $CUT \
        --rehearsal --rollout-limit 1 --execs 30 --tranche $TRANCHE $ACT_ARGS --steps 40 --eval-every 40 || exit 1
      $TRAIN --scene "$(scene so101)" --output-dir "$R/second" --data-dirs $N24 $VCAP --episode-limits 40 40 --cut-actions 0 $CUT \
        --init-checkpoint "$R/first/model/act.pt" --rehearsal --rollout-limit 1 --execs 30 --tranche $TRANCHE $ACT_ARGS --steps 40 --eval-every 40 || exit 1
      for sc in so101 so101_servo; do cell "$R" low_first_s202_exec30 "$R/second/model/act.pt" 30 $sc --limit 3; done
      [ $FAILED = 0 ] && { $ENVV $PY -u $ROOT/tools/training_order_report.py --root "$R" --reference-root "$R" --probe-root "$PT" || FAILED=1; } ;;
    cells)       # cells <run name>: the 100 placements on both scenes, replanning every 30
      name=$2; ckpt=$T/$name/model/act.pt
      [ -f "$ckpt" ] || { echo "no checkpoint for $name" >&2; exit 1; }
      for sc in so101_servo so101; do cell "$T" ${name}_exec30 "$ckpt" 30 $sc; done
      $REPORT || FAILED=1 ;;
    report) $REPORT || FAILED=1 ;;
    *) echo "unknown stage $1" >&2; exit 2 ;;
  esac
  exit $FAILED
}

if [ "${1:-}" = "--stage" ]; then shift; stage "$@"; fi
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
for f in "$N24/train_manifest.path" "$VCAP/train_manifest.path" "$PT/plans/so101.json" "$PT/plans/so101_servo.json" \
         "$PT/cells/teacher__so101/trace_control.npz" "$PT/cells/teacher__so101_servo/trace_control.npz" "$ROOT/$NOTE" \
         "$ROOT/tools/inherited_generalization_report.py"; do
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
train() {   # train <name> <job it waits for> <trainer args...>: prints the job to wait for (the gate if it already finished)
  local name=$1 dep=$2; shift 2
  if [ -f "$T/$name/result.json" ]; then echo "$dep"; return; fi
  q "to-train-$name" -D "$dep" $TRAIN --output-dir "$T/$name" --run-name "to-$name" --tranche $TRANCHE $ACT_ARGS --steps $HALF --execs 30 "$@"
}
arm() {     # arm <name> <first-half name> <first-half job> <seed> <second-half data...>
  local name=$1 first=$2 dep=$3 seed=$4; shift 4
  local j
  j=$(train "$name" "$dep" "$@" --init-checkpoint "$T/$first/model/act.pt" --seed $((seed + 1000)))
  JOBS+=("$name:$j/$(q "to-cells-$name" -D "$j" bash "$SELF" --stage cells "$name")")
}
GATE=$(q to-rehearsal bash "$SELF" --stage rehearsal)
for seed in 202 101; do
  FA=$(train first_a_s$seed  "$GATE" $A_DATA  --seed $seed)
  FB=$(train first_b_s$seed  "$GATE" $B_DATA  --seed $seed)
  FM=$(train first_ab_s$seed "$GATE" $AB_DATA --seed $seed)
  arm low_first_s$seed     first_a_s$seed  "$FA" $seed $AB_DATA
  arm high_first_s$seed    first_b_s$seed  "$FB" $seed $AB_DATA
  arm mixed_s$seed         first_ab_s$seed "$FM" $seed $AB_DATA
  arm low_then_high_s$seed first_a_s$seed  "$FA" $seed $B_DATA
done
LAST=$(q to-report bash "$SELF" --stage report)
ANALYSIS=$(q analysis bash "$ROOT/tools/queue_analysis.sh" --experiment $EXPERIMENT --note $NOTE --dir "$T" --jobs "$GATE-$LAST")
MSG="training-order test queued: rehearsal gate $GATE, ${#JOBS[@]} arms with cells (${JOBS[0]} .. ${JOBS[-1]}), report $LAST, analysis $ANALYSIS"
if [ $DRY = 1 ]; then echo "(dry run) $MSG"; else echo "[$(date '+%F %T')] $MSG" | tee -a "$LOG"; fi
