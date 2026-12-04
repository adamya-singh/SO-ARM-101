#!/usr/bin/env bash
# Is it more efficient to train the low skill first? The redo (2026-11-28, experiment 65, notes/training-order-redo-20261128.md)
# Experiment 59 with three things put right:
#   - the stiff whole demonstrations (B) come from cap2400_s30 (experiment 64's capture, a frame every 30 actions like
#     the A data), not from cap2400 (a frame every 18);
#   - every run uses ONE set of normalisation statistics, experiment 64's (its stats/stats.json: all of its data as
#     whole demonstrations, which contains the A + B data here), given to every first half and every second half
#     (vla_finetune.py --stats-from), so this experiment and its reference share their input scaling. In experiment
#     59 a second half kept its first half's statistics, and a first half on approach-only data had fitted the
#     progress input to 0..0.5, so on whole demonstrations that input was clipped from about action 240 on;
#   - three seeds, and cells at replanning every 30 and every 90.
# A = the first 4,800 demonstrations of the physics-v2 capture, approach only (cut at action 250), servo strength drawn
# per episode. B = 2,400 whole demonstrations on stiff servos. Every arm is one ACT trained in two halves, the second
# starting from the first half's weights with a fresh schedule:
#   low_first      A        then A + B     seeds 202, 101, 303
#   high_first     B        then A + B
#   mixed          A + B    then A + B
#   low_then_high  A        then B         (extra, not in the decision: is A forgotten without replay?)
#   reference: experiment 64's test arm (A + B, the gate's full step count in one run), read from its folder by the report
# Steps: experiment 59 trained two halves of 10,000 against a 40,000-step reference, so each half was a quarter of the
# reference. The ratio is kept: each half = the gate's step count / 4 (whole steps). Learning rates and KL weight are the
# gate's too; a training job asks `tools/act_baseline_settings.py --flags` when it RUNS and fails if there is no gate.
# Order: a rehearsal that gates everything else, 9 first halves, 12 second halves each followed
# by its cells, the report (no dependency), the analysis (no dependency). Resumable: finished runs and cells are skipped.
#   simulation_code/queue_training_order_redo_20261128.sh [--dry-run] [--after <tsp id>]
#   simulation_code/queue_training_order_redo_20261128.sh --stage <rehearsal|train NAME|cells NAME|report>
# --dry-run prints every tsp command in order and queues nothing. --after makes the first job wait for (-D) that job;
# give it experiment 64's statistics or report job, because cap2400_s30 and 64's stats/stats.json have to exist before
# the rehearsal runs. Without them and without --after the script refuses to queue.
# The last line printed is REPORT_JOB=<id>.
set -uo pipefail
ROOT=/home/win10ubuntu/projects/SO-ARM-101
PY=/home/win10ubuntu/miniforge3/envs/lerobot/bin/python
ENVV="env PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONPATH=$ROOT/src:/home/win10ubuntu/projects/lerobot-fork/src"
E=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/experiments
T=$E/training_order_redo_20261128
PT=$E/feature_probes_20261118                 # the 100-placement suite, the plans and the teacher cells
REF=$E/inherited_generalization_redo_20261128 # experiment 64: its test arm is the reference, and it holds cap2400_s30
LOG=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/QUEUE_LOG.txt
SELF=$ROOT/simulation_code/queue_training_order_redo_20261128.sh
NOTE=notes/training-order-redo-20261128.md
PREDICTIONS=notes/training-order-redo-20261128-predictions.json
EXPERIMENT=65
SETTINGS_TOOL=$ROOT/tools/act_baseline_settings.py
TOOL="$ENVV $PY -u $ROOT/tools/feature_probes.py"
TRAIN="$ENVV $PY -u $ROOT/tools/vla_finetune.py --model act"
REPORT="$ENVV $PY -u $ROOT/tools/training_order_report.py --layout redo --root $T --reference-root $REF --probe-root $PT"
TRANCHE=training-order-redo-20261128
ACT_ARGS=$($PY -c "import json; print(json.load(open('$E/retry_tranche_20261004/budget.json'))['act_ft_args'])")
scene() { echo "$ROOT/simulation_code/model/bench_pick_replace_v1_$1/scene_bench_pick_replace_v1.xml"; }
S30=$REF/cap2400_s30                            # B: stiff (nominal SO-101) servos, 2,400 placements, whole, a frame every 30
VCAP=$E/physics_v2_20261108/capture7200         # A: physics v2, servo strength drawn per episode; the first 4,800, cut off
CUT=250                                         # probes.CLOSURE_STEP: the row just before the jaws close on the cube
STATS=$REF/stats/stats.json                     # the one set of normalisation statistics: experiment 64's (its igr-stats job)
SEEDS="202 101 303"
MARK=$T/rehearsal_passed                        # written by a rehearsal that passed; the report and the analysis need it
A_DATA="--scene $(scene so101_servo) --data-dirs $VCAP --episode-limits 4800 --cut-actions $CUT"
B_DATA="--scene $(scene so101) --data-dirs $S30 --cut-actions 0"
AB_DATA="--scene $(scene so101) --data-dirs $S30 $VCAP --episode-limits 0 4800 --cut-actions 0 $CUT"

settings() {   # the gate's flags, read when the job runs: "--lr <v> --backbone-lr <v> --kl-weight <v> --steps <n>"
  local out
  out=$($ENVV $PY "$SETTINGS_TOOL" --flags ${1:+--gate "$1"}) || { echo "FAILED: tools/act_baseline_settings.py --flags exited non-zero: experiment 63's gate has not written its settings. Nothing was trained." >&2; return 1; }
  [[ "$out" =~ ^--lr\ [^\ ]+\ --backbone-lr\ [^\ ]+\ --kl-weight\ [^\ ]+\ --steps\ [0-9]+$ ]] || { echo "FAILED: tools/act_baseline_settings.py --flags printed something else than '--lr <v> --backbone-lr <v> --kl-weight <v> --steps <n>': $out" >&2; return 1; }
  echo "$out"
}
train_args() { # train_args <run name>: everything but the gate's flags and the half's step count; a run is <arm>_s<seed>
  local name=$1 arm=${1%_s*} seed=${1##*_s} data first=""
  case $arm in
    first_a)       data=$A_DATA ;;
    first_b)       data=$B_DATA ;;
    first_ab)      data=$AB_DATA ;;
    low_first)     data=$AB_DATA; first=first_a ;;
    high_first)    data=$AB_DATA; first=first_b ;;
    mixed)         data=$AB_DATA; first=first_ab ;;
    low_then_high) data=$B_DATA;  first=first_a ;;
    *) echo "unknown run $name" >&2; return 1 ;;
  esac
  local start="--seed $seed"
  [ -n "$first" ] && start="--init-checkpoint $T/${first}_s$seed/model/act.pt --seed $((seed + 1000))"
  echo "$data --output-dir $T/$name --run-name tor-$name --tranche $TRANCHE --stats-from $STATS $ACT_ARGS --execs 30 $start"
}

FAILED=0
cell() {  # cell <root> <cell name> <checkpoint> <execute> <scene> [extra args...]
  local root=$1 name=$2 ckpt=$3 exec=$4 sc=$5; shift 5
  $TOOL run --kind vla --checkpoint "$ckpt" --execute "$exec" --scene "$(scene $sc)" --plan "$PT/plans/$sc.json" \
    --workers 10 --output-dir "$root/cells/${name}__$sc" --probes swap_elbow "$@" || { echo "CELL FAILED ${name}__$sc" >&2; FAILED=1; }
}

stage() {
  case $1 in
    rehearsal)   # the shared statistics, a first half on A only and one on A + B, a second half started from the first,
                 # the cells and the report, on a few steps and 3 placements
      R=$T/rehearsal; rm -rf "$R" "$MARK"
      [ -f "$STATS" ] || { echo "FAILED: no shared statistics $STATS (experiment 64's statistics job)" >&2; exit 1; }
      # Run before experiment 63 has finished (the rehearsals are moved to the front of the queue so a broken script is
      # found now and not days later), the real gate does not exist yet: the rehearsal then takes the settings that
      # experiment 63's own rehearsal wrote. Only the rehearsal may do this; a training job reads the real gate or fails.
      RGATE=$E/act_baseline_redo_20261128/gate.json
      [ -f "$RGATE" ] || RGATE=$E/act_baseline_redo_20261128/rehearsal/gate.json
      echo "rehearsal settings from $RGATE"
      SET=$(settings "$RGATE") || exit 1
      SMALL="--rehearsal --rollout-limit 1 --execs 30 --tranche $TRANCHE --stats-from $STATS $ACT_ARGS $SET --steps 40 --eval-every 40"
      $TRAIN --scene "$(scene so101_servo)" --output-dir "$R/first_a" --data-dirs $VCAP --episode-limits 40 --cut-actions $CUT $SMALL || exit 1
      $TRAIN --scene "$(scene so101)" --output-dir "$R/first_ab" --data-dirs $S30 $VCAP --episode-limits 40 40 --cut-actions 0 $CUT $SMALL || exit 1
      cmp "$R/first_a/stats.json" "$R/first_ab/stats.json" \
        || { echo "FAILED: a first half on A and a first half on A + B ended up with different stats.json" >&2; exit 1; }
      $PY -c "
import json, sys
import numpy as np
given = json.load(open('$STATS'))
runs = {n: json.load(open('$R/' + n + '/stats.json')) for n in sys.argv[1:]}
same = all(given.keys() == u.keys() and all(np.array_equal(np.float32(given[k]), np.float32(u[k])) for k in given) for u in runs.values())
print('statistics of', ', '.join(runs), 'equal the shared ones:', same, '; progress input fitted up to', given['state_q99'][6])
sys.exit(0 if same and given['state_q99'][6] > 0.9 else 1)" first_a first_ab || { echo "FAILED: the rehearsal runs did not use the shared statistics, or these do not cover a whole demonstration" >&2; exit 1; }
      $TRAIN --scene "$(scene so101)" --output-dir "$R/second" --data-dirs $S30 $VCAP --episode-limits 40 40 --cut-actions 0 $CUT \
        --init-checkpoint "$R/first_a/model/act.pt" $SMALL || exit 1
      cmp "$R/first_a/stats.json" "$R/second/stats.json" || { echo "FAILED: the second half's stats.json differs from its first half's" >&2; exit 1; }
      for sc in so101 so101_servo; do cell "$R" low_first_s202_exec30 "$R/second/model/act.pt" 30 $sc --limit 3; done
      [ $FAILED = 0 ] && { $ENVV $PY -u $ROOT/tools/training_order_report.py --layout redo --root "$R" --reference-root "$R" --probe-root "$PT" || FAILED=1; }
      [ $FAILED = 0 ] && date > "$MARK" ;;
    train)       # train <run name>: the settings are read now; a half is a quarter of the gate's steps
      name=$2
      [ -f "$T/$name/result.json" ] && { echo "$name has finished already"; exit 0; }
      ARGS=$(train_args "$name") || exit 2
      [ -f "$STATS" ] || { echo "FAILED: no shared statistics $STATS" >&2; exit 1; }
      if [[ "$ARGS" =~ --init-checkpoint\ ([^\ ]+) ]]; then
        [ -f "${BASH_REMATCH[1]}" ] || { echo "FAILED: no first-half checkpoint ${BASH_REMATCH[1]}" >&2; exit 1; }
      fi
      SET=$(settings) || exit 1
      HALF=$(( ${SET##*--steps } / 4 ))
      [ "$HALF" -ge 1 ] || { echo "FAILED: the gate's step count gives no half: $SET" >&2; exit 1; }
      echo "TRAIN $name with $SET, this half $HALF steps"
      $TRAIN $ARGS $SET --steps $HALF || FAILED=1 ;;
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
    --after) AFTER=${2:?--after needs a tsp job id}; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

# Pre-queue architecture & Exp 64 gate (2026-12-04):
# Decide whether Experiments 64 & 65 should use the new --no-vae / smaller-transformer ACT policy (Experiments 61 & 62)
# or the old 52M VAE + big-transformer ACT policy (Experiment 63's gate.json), and chain after Experiment 64.
if [ $DRY = 1 ]; then
  echo "(dry run) HELD AT GATE (2026-12-04): decide whether to use the --no-vae / smaller-transformer policy (Exps 61-62) or the old 52M VAE + big-transformer policy (Exp 63) alongside Exp 64 before queueing. Remove this gate in $SELF once decided." >&2
else
  echo "BLOCKED BY GATE (2026-12-04): Experiment 65 is in 'planned' status. Decide whether to use the --no-vae / smaller-transformer policy (Exps 61-62) or the old 52M VAE + big-transformer policy (Exp 63) alongside Exp 64 before queueing; see $NOTE and remove this gate once decided." >&2
  exit 1
fi
for f in "$VCAP/train_manifest.path" "$PT/plans/so101.json" "$PT/plans/so101_servo.json" \
         "$PT/cells/teacher__so101/trace_control.npz" "$PT/cells/teacher__so101_servo/trace_control.npz" \
         "$ROOT/tools/inherited_generalization_report.py"; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done
for f in "$ROOT/$NOTE" "$ROOT/$PREDICTIONS" "$SETTINGS_TOOL"; do   # written by others; a dry run only says so
  [ -f "$f" ] && continue
  if [ $DRY = 1 ]; then echo "(dry run) NOT THERE YET, needed before queueing: $f" >&2; else echo "missing $f" >&2; exit 1; fi
done
for f in "$S30/train_manifest.path" "$STATS"; do   # experiment 64's capture and statistics jobs make them
  [ -f "$f" ] && continue
  if [ -z "$AFTER" ] && [ $DRY = 0 ]; then echo "no $f yet: queue experiment 64 first and pass --after <its statistics or report job>" >&2; exit 1; fi
  echo "note: $f is not there yet; the rehearsal needs it when it runs" >&2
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
train() {   # train <name> <job it waits for>: prints the job to wait for (the one given if the run already finished)
  local name=$1 dep=$2
  if [ -f "$T/$name/result.json" ]; then echo "$dep"; return; fi
  [ $DRY = 1 ] && echo "    # when it runs: $TRAIN $(train_args "$name") \$($SETTINGS_TOOL --flags) --steps <the gate's steps / 4>" >&2
  q "tor-train-$name" -D "$dep" bash "$SELF" --stage train "$name"
}
arm() {     # arm <name> <first-half job>: the second half and then its cells
  local name=$1 j
  j=$(train "$name" "$2")
  JOBS+=("$name:$j/$(q "tor-cells-$name" -D "$j" bash "$SELF" --stage cells "$name")")
}
GATE=$(q tor-rehearsal -D "$AFTER" bash "$SELF" --stage rehearsal)
FIRST=$GATE
for seed in $SEEDS; do
  FA=$(train first_a_s$seed  "$GATE")
  FB=$(train first_b_s$seed  "$GATE")
  FM=$(train first_ab_s$seed "$GATE")
  arm low_first_s$seed     "$FA"
  arm high_first_s$seed    "$FB"
  arm mixed_s$seed         "$FM"
  arm low_then_high_s$seed "$FA"
done
LAST=$(q tor-report bash "$SELF" --stage report)
ANALYSIS=$(q analysis bash "$SELF" --stage analysis "$FIRST-$LAST")
MSG="training-order redo queued: rehearsal gate $GATE, ${#JOBS[@]} arms with cells (${JOBS[0]} .. ${JOBS[-1]}), report $LAST, analysis $ANALYSIS"
if [ $DRY = 1 ]; then echo "(dry run) $MSG"; else echo "[$(date '+%F %T')] $MSG" | tee -a "$LOG"; fi
echo "REPORT_JOB=$LAST"
