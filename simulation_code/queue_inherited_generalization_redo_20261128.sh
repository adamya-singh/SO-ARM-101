#!/usr/bin/env bash
# Is generalization inherited? The redo (2026-11-28, experiment 64, notes/inherited-generalization-redo-20261128.md)
# Experiment 58 trained on captures stored at different frame spacings (cap2400 a frame every 18 actions, cap4800 and
# capture7200 every 30). Replanning every 30 then asked the policies about actions one capture never showed, which moved
# the lift by a few millimetres on a result decided by a few millimetres. Here every capture has a frame every 30
# actions, every arm has three seeds, and the floor and the ceiling are trained here like every other arm.
#   new capture  cap2400_s30: 2,400 stiff-servo placements recorded exactly as cap2400 was, but --frame-row-stride 30 and
#                suite seed 18 (cap2400 used 12, cap4800 14, capture7200 17; 8, 15, 16, 21, 30-37 and 99 are also taken)
#   arms, each at seeds 202, 101, 303 (whole = --cut-actions 0, approach-only = cut at action 250):
#     test             2,400 whole, stiff (cap2400_s30) + 4,800 approach-only across servo strengths (capture7200)
#     control          2,400 whole, stiff (cap2400_s30) + 4,800 approach-only, stiff (cap4800)
#     test_all         7,200 whole, stiff (cap4800 + cap2400_s30) + every approach-only demonstration of capture7200
#     floor            7,200 whole, stiff (cap4800 + cap2400_s30)
#     ceiling          every whole demonstration of capture7200 (every servo strength)
#     floor_matched    2,400 whole, stiff (cap2400_s30)
#     ceiling_matched  the first 2,400 whole demonstrations of capture7200
#   21 trainers; nothing is reused from experiment 58 or from older policies.
# One set of normalisation statistics for every run (and for experiment 65, whose reference is this test arm): computed
# once, on the CPU, from all the data the experiment uses as whole demonstrations (cap2400_s30 + cap4800 + capture7200,
# no cut, no limit, seed 202) into stats/stats.json and given to every trainer (vla_finetune.py --stats-from). A state
# input beyond its statistics is clipped, so with statistics of its own a stiff-only arm would clip soft-scene joint
# readings that the test arm does not: a difference in input scaling, not in what was learned.
# Learning rates, KL weight and steps are experiment 63's: each training job asks `tools/act_baseline_settings.py --flags`
# when it RUNS (not when it is queued) and fails if the gate has not written its settings. The flags come after the
# baseline arguments, so the gate's --steps replaces theirs.
# Evaluation as experiment 58: the 100 probe placements, scenes so101 and so101_servo, replanning every 30 and every 90.
# Order: the capture, the statistics, a rehearsal that gates everything else, then per run the trainer and its cells, the report (no
# dependency), the analysis (no dependency). Resumable: a finished capture, trainer or cell is not run again.
#   simulation_code/queue_inherited_generalization_redo_20261128.sh [--dry-run] [--after <tsp id>]
#   simulation_code/queue_inherited_generalization_redo_20261128.sh --stage <stats|rehearsal|train NAME|cells NAME|report>
# --dry-run prints every tsp command in order and queues nothing. --after makes the first job wait for (-D) that job.
# The last line printed is REPORT_JOB=<id>, for the queue that comes next.
set -uo pipefail
ROOT=/home/win10ubuntu/projects/SO-ARM-101
PY=/home/win10ubuntu/miniforge3/envs/lerobot/bin/python
ENVV="env PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONPATH=$ROOT/src:/home/win10ubuntu/projects/lerobot-fork/src"
E=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/experiments
T=$E/inherited_generalization_redo_20261128
PT=$E/feature_probes_20261118                 # the 100-placement suite, the plans and the teacher cells
LOG=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/QUEUE_LOG.txt
SELF=$ROOT/simulation_code/queue_inherited_generalization_redo_20261128.sh
NOTE=notes/inherited-generalization-redo-20261128.md
PREDICTIONS=notes/inherited-generalization-redo-20261128-predictions.json
EXPERIMENT=64
SETTINGS_TOOL=$ROOT/tools/act_baseline_settings.py
TOOL="$ENVV $PY -u $ROOT/tools/feature_probes.py"
TRAIN="$ENVV $PY -u $ROOT/tools/vla_finetune.py --model act"
REPORT="$ENVV $PY -u $ROOT/tools/inherited_generalization_report.py --layout redo --root $T --probe-root $PT"
TRANCHE=inherited-generalization-redo-20261128
ACT_ARGS=$($PY -c "import json; print(json.load(open('$E/retry_tranche_20261004/budget.json'))['act_ft_args'])")
scene() { echo "$ROOT/simulation_code/model/bench_pick_replace_v1_$1/scene_bench_pick_replace_v1.xml"; }
B=$E/so101_benchmark_20261106/so101
S30=$T/cap2400_s30                              # NEW: stiff (nominal SO-101) servos, 2,400 placements, a frame every 30 actions
N48=$B/cap4800                                  # stiff servos, 4,800 other placements, a frame every 30 actions
VCAP=$E/physics_v2_20261108/capture7200         # physics v2: servo strength drawn per episode, soft to stiff; a frame every 30
CAPTURE_SEED=18
CUT=250                                         # probes.CLOSURE_STEP: the row just before the jaws close on the cube
STATS=$T/stats/stats.json                       # the one set of normalisation statistics (also experiment 65's)
STATS_SEED=202                                  # the statistics are read from 40,000 sampled rows; this seeds the draw
SEEDS="202 101 303"
MARK=$T/rehearsal_passed                        # written by a rehearsal that passed; the report and the analysis need it
ARMS="test control floor_matched ceiling_matched test_all floor ceiling"

settings() {   # the gate's flags, read when the job runs: "--lr <v> --backbone-lr <v> --kl-weight <v> --steps <n>"
  local out
  out=$($ENVV $PY "$SETTINGS_TOOL" --flags ${1:+--gate "$1"}) || { echo "FAILED: tools/act_baseline_settings.py --flags exited non-zero: experiment 63's gate has not written its settings. Nothing was trained." >&2; return 1; }
  [[ "$out" =~ ^--lr\ [^\ ]+\ --backbone-lr\ [^\ ]+\ --kl-weight\ [^\ ]+\ --steps\ [0-9]+$ ]] || { echo "FAILED: tools/act_baseline_settings.py --flags printed something else than '--lr <v> --backbone-lr <v> --kl-weight <v> --steps <n>': $out" >&2; return 1; }
  echo "$out"
}
data_args() {  # data_args <arm>: the scene the trainer's own rollouts use and the data, as the trainer's arguments
  case $1 in
    test)            echo "--scene $(scene so101) --data-dirs $S30 $VCAP --episode-limits 0 4800 --cut-actions 0 $CUT" ;;
    control)         echo "--scene $(scene so101) --data-dirs $S30 $N48 --episode-limits 0 4800 --cut-actions 0 $CUT" ;;
    test_all)        echo "--scene $(scene so101) --data-dirs $N48 $S30 $VCAP --cut-actions 0 0 $CUT" ;;
    floor)           echo "--scene $(scene so101) --data-dirs $N48 $S30 --cut-actions 0 0" ;;
    ceiling)         echo "--scene $(scene so101_servo) --data-dirs $VCAP --cut-actions 0" ;;
    floor_matched)   echo "--scene $(scene so101) --data-dirs $S30 --cut-actions 0" ;;
    ceiling_matched) echo "--scene $(scene so101_servo) --data-dirs $VCAP --episode-limits 2400 --cut-actions 0" ;;
    *) return 1 ;;
  esac
}
train_args() { # train_args <run name>: everything but the gate's flags; a run is <arm>_s<seed>
  local name=$1 arm=${1%_s*} seed=${1##*_s} data
  data=$(data_args "$arm") || { echo "unknown run $name" >&2; return 1; }
  echo "$data --output-dir $T/$name --run-name igr-$name --tranche $TRANCHE --stats-from $STATS $ACT_ARGS --execs 30 --seed $seed"
}

FAILED=0
cell() {  # cell <root> <cell name> <checkpoint> <execute> <scene> [extra args...]
  local root=$1 name=$2 ckpt=$3 exec=$4 sc=$5; shift 5
  $TOOL run --kind vla --checkpoint "$ckpt" --execute "$exec" --scene "$(scene $sc)" --plan "$PT/plans/$sc.json" \
    --workers 10 --output-dir "$root/cells/${name}__$sc" --probes swap_elbow "$@" || { echo "CELL FAILED ${name}__$sc" >&2; FAILED=1; }
}

stage() {
  case $1 in
    stats)       # the statistics of all the data, whole demonstrations, on the CPU: no model is built
      [ -f "$STATS" ] && { echo "$STATS is there already"; exit 0; }
      $TRAIN --stats-only --scene "$(scene so101)" --data-dirs $S30 $N48 $VCAP --cut-actions 0 0 0 --output-dir "$T/stats" \
        --tranche $TRANCHE --seed $STATS_SEED || FAILED=1 ;;
    rehearsal)   # the new capture, the shared statistics, the gate's settings, the cut-off loader, the cells and the report,
                 # on a few steps and 3 placements; a stiff-only run and a test-style run must both carry the shared statistics
      R=$T/rehearsal; rm -rf "$R" "$MARK"
      [ -f "$STATS" ] || { echo "FAILED: no shared statistics $STATS (the statistics job)" >&2; exit 1; }
      # Run before experiment 63 has finished (the rehearsals are moved to the front of the queue so a broken script is
      # found now and not days later), the real gate does not exist yet: the rehearsal then takes the settings that
      # experiment 63's own rehearsal wrote. Only the rehearsal may do this; a training job reads the real gate or fails.
      RGATE=$E/act_baseline_redo_20261128/gate.json
      [ -f "$RGATE" ] || RGATE=$E/act_baseline_redo_20261128/rehearsal/gate.json
      echo "rehearsal settings from $RGATE"
      SET=$(settings "$RGATE") || exit 1
      SMALL="--rehearsal --rollout-limit 1 --execs 30 --tranche $TRANCHE --stats-from $STATS $ACT_ARGS $SET --steps 40 --eval-every 40"
      $TRAIN --scene "$(scene so101)" --output-dir "$R/stiff_only" --data-dirs $S30 --episode-limits 40 --cut-actions 0 $SMALL || exit 1
      $TRAIN --scene "$(scene so101)" --output-dir "$R/train" --data-dirs $S30 $VCAP --episode-limits 40 40 --cut-actions 0 $CUT $SMALL || exit 1
      cmp "$R/stiff_only/stats.json" "$R/train/stats.json" \
        || { echo "FAILED: a stiff-only run and a test-style run ended up with different stats.json" >&2; exit 1; }
      $PY -c "
import json, sys
import numpy as np
given = json.load(open('$STATS'))
runs = {n: json.load(open('$R/' + n + '/stats.json')) for n in sys.argv[1:]}
same = all(given.keys() == u.keys() and all(np.array_equal(np.float32(given[k]), np.float32(u[k])) for k in given) for u in runs.values())
print('statistics of', ', '.join(runs), 'equal the shared ones:', same, '; progress input fitted up to', given['state_q99'][6])
sys.exit(0 if same and given['state_q99'][6] > 0.9 else 1)" stiff_only train || { echo "FAILED: the rehearsal runs did not use the shared statistics, or these do not cover a whole demonstration" >&2; exit 1; }
      $PY -c "import json,sys; s=json.load(open('$R/train/identity.json'))['frame_row_strides']; print('frame row strides', s); sys.exit(0 if s == [30, 30] else 1)" \
        || { echo "FAILED: the rehearsal's captures are not both stored every 30 actions" >&2; exit 1; }
      for sc in so101 so101_servo; do cell "$R" test_s202_exec30 "$R/train/model/act.pt" 30 $sc --limit 3; done
      [ $FAILED = 0 ] && { $ENVV $PY -u $ROOT/tools/inherited_generalization_report.py --layout redo --root "$R" --probe-root "$PT" || FAILED=1; }
      [ $FAILED = 0 ] && date > "$MARK" ;;
    train)       # train <run name>: the settings are read now
      name=$2
      [ -f "$T/$name/result.json" ] && { echo "$name has finished already"; exit 0; }
      ARGS=$(train_args "$name") || exit 2
      [ -f "$STATS" ] || { echo "FAILED: no shared statistics $STATS" >&2; exit 1; }
      SET=$(settings) || exit 1
      echo "TRAIN $name with $SET"
      $TRAIN $ARGS $SET || FAILED=1 ;;
    cells)       # cells <run name>: the 100 placements on both scenes at both replanning intervals
      name=$2; ckpt=$T/$name/model/act.pt
      [ -f "$ckpt" ] || { echo "no checkpoint for $name" >&2; exit 1; }
      for x in 30 90; do
        tag=$name; [ $x = 30 ] && tag=${name}_exec30
        for sc in so101_servo so101; do cell "$T" $tag "$ckpt" $x $sc; done
      done
      $REPORT || FAILED=1 ;;
    report) [ -f "$MARK" ] || { echo "The rehearsal did not pass, so there is nothing to read: no report." >&2; exit 3; }
            $REPORT || FAILED=1 ;;
    analysis) [ -f "$MARK" ] || { echo "The rehearsal did not pass, so there is nothing to read: no analysis." >&2; exit 3; }
            exec bash "$ROOT/tools/queue_analysis.sh" --experiment $EXPERIMENT --note $NOTE --dir "$T" --predictions $PREDICTIONS --jobs "${2:-}" ;;
    *) echo "unknown stage $1" >&2; exit 2 ;;
  esac
  exit $FAILED
}

if [ "${1:-}" = "--stage" ]; then shift; stage "$@"; fi
DRY=0; AFTER=""
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1; shift ;;
    --after) AFTER=${2:?--after needs a tsp id}; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

# Pre-queue architecture decision gate (2026-12-04):
# Decide whether Experiment 64 should use the new --no-vae / smaller-transformer ACT policy (Experiments 61 & 62)
# or the old 52M VAE + big-transformer ACT policy (Experiment 63's gate.json) before queueing.
if [ $DRY = 1 ]; then
  echo "(dry run) HELD AT GATE (2026-12-04): decide whether to use the --no-vae / smaller-transformer policy (Exps 61-62) or the old 52M VAE + big-transformer policy (Exp 63) before queueing. Remove this gate in $SELF once decided." >&2
else
  echo "BLOCKED BY GATE (2026-12-04): Experiment 64 is in 'planned' status. Decide whether to use the --no-vae / smaller-transformer policy (Exps 61-62) or the old 52M VAE + big-transformer policy (Exp 63) before queueing; see $NOTE and remove this gate once decided." >&2
  exit 1
fi
for f in "$B/cap4800/heldout_manifest.path" "$N48/train_manifest.path" "$VCAP/train_manifest.path" "$PT/plans/so101.json" "$PT/plans/so101_servo.json" \
         "$PT/cells/teacher__so101/trace_control.npz" "$PT/cells/teacher__so101_servo/trace_control.npz"; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done
for f in "$ROOT/$NOTE" "$ROOT/$PREDICTIONS" "$SETTINGS_TOOL"; do   # written by others; a dry run only says so
  [ -f "$f" ] && continue
  if [ $DRY = 1 ]; then echo "(dry run) NOT THERE YET, needed before queueing: $f" >&2; else echo "missing $f" >&2; exit 1; fi
done
q() {   # q <label> [-D id] command...
  local label=$1; shift
  local dep=()
  if [ "$1" = "-D" ]; then [ -n "$2" ] && dep=(-D "$2"); shift 2; fi
  if [ $DRY = 1 ]; then echo "tsp -L $label ${dep[*]} $*" >&2; echo 0; return; fi
  tsp -L "$label" "${dep[@]}" "$@"
}
[ $DRY = 1 ] || mkdir -p "$T"
JOBS=()
FIRST=""
# The capture: cap2400's own command (queue_so101_benchmark_20261106.sh) with the stride, the seed and the folder changed.
CAP=""
grep -q '"status": "complete"' "$S30/progress.json" 2>/dev/null || CAP=$(q igr-capture2400 -D "$AFTER" $ENVV $PY -u $ROOT/tools/capture_placements.py \
  --model "$(scene so101)" --output-dir $S30 --count 2400 --suite-seed $CAPTURE_SEED --frame-row-stride 30 --heldout-from $B/cap4800 --workers 12)
ST=""
[ -f "$STATS" ] || ST=$(q igr-stats -D "${CAP:-$AFTER}" bash "$SELF" --stage stats)
[ $DRY = 1 ] && [ -n "$ST" ] && echo "    # runs: $TRAIN --stats-only --scene $(scene so101) --data-dirs $S30 $N48 $VCAP --cut-actions 0 0 0 --output-dir $T/stats --tranche $TRANCHE --seed $STATS_SEED" >&2
FIRST=${CAP:-$ST}
GATE=$(q igr-rehearsal -D "${ST:-${CAP:-$AFTER}}" bash "$SELF" --stage rehearsal)
[ -z "$FIRST" ] && FIRST=$GATE
run() {   # run <name>: the trainer (unless it finished) and then its cells
  local name=$1 j=$GATE
  if [ ! -f "$T/$name/result.json" ]; then
    [ $DRY = 1 ] && echo "    # when it runs: $TRAIN $(train_args "$name") \$($SETTINGS_TOOL --flags)" >&2
    j=$(q "igr-train-$name" -D "$GATE" bash "$SELF" --stage train "$name")
  fi
  JOBS+=("$name:$j/$(q "igr-cells-$name" -D "$j" bash "$SELF" --stage cells "$name")")
}
for seed in $SEEDS; do for arm in $ARMS; do run "${arm}_s$seed"; done; done
LAST=$(q igr-report bash "$SELF" --stage report)
ANALYSIS=$(q analysis bash "$SELF" --stage analysis "$FIRST-$LAST")
MSG="inherited-generalization redo queued: capture ${CAP:-already there}, statistics ${ST:-already there}, rehearsal gate $GATE, ${#JOBS[@]} trainers with cells (${JOBS[0]} .. ${JOBS[-1]}), report $LAST, analysis $ANALYSIS"
if [ $DRY = 1 ]; then echo "(dry run) $MSG"; else echo "[$(date '+%F %T')] $MSG" | tee -a "$LOG"; fi
echo "REPORT_JOB=$LAST"
