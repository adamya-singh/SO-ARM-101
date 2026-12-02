#!/usr/bin/env bash
# Experiment 75: the ACT retrained on the corrected joint map (2026-12-01, notes/corrected-map-retrain-20261201.md).
# The bubble-level check (experiment 70) found the joint zeros 8 to 17 degrees off; every capture and policy so far was
# made on that geometry. This records the data again on the corrected scene and trains the real-arm candidate on it.
#
#   suite    100 placements for this scene, screened with the teacher (seed 41, as experiment 61's): CPU
#   rehearse every path below on toy sizes, under rehearsal/ (nothing in it may be quoted); everything waits for it
#   capture  7,200 placements, a frame every 30 actions, randomized physics v2, plus its own held-out set (seed 8)
#   train    three seeds (202, 101, 303) at the settings experiment 61's gate has chosen when the job STARTS
#            (tools/act_baseline_settings.py); today's settings (lr 1e-4, backbone 1e-5, KL 10, 40,000 steps) if the gate
#            has not been written yet. Which one was used is recorded in runs/<name>/settings_source.txt.
#   cells    every policy: servo, real_like_v1, bench_physics_v2 at execute 30 on the 100 placements
#   report   tools/corrected_map_report.py -> report.json (per seed and pooled, the candidate seed, the teacher's ceiling)
#   analysis tools/queue_analysis.sh, last and without a dependency
#
# NOT queued by default: it is kept ready in the Agentic Journal and sent from there (tools/journal_launch.sh).
#   simulation_code/queue_corrected_map_retrain_20261201.sh [--dry-run [--json]] [--front]
#   simulation_code/queue_corrected_map_retrain_20261201.sh --stage <suite | capture | rehearsal | train SEED | cells SEED | report | analysis IDS>
# --front moves this experiment's jobs ahead of everything waiting (tsp -u on each, last job first).
# Test hooks: QUEUE_ROOT_OVERRIDE (results folder), CMR_TRAINER, CMR_EVAL (the two commands).
set -uo pipefail
ROOT=/home/win10ubuntu/projects/SO-ARM-101
PY=/home/win10ubuntu/miniforge3/envs/lerobot/bin/python
ENVV="env PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl CUDA_LAUNCH_BLOCKING=1 PYTHONPATH=$ROOT/src:/home/win10ubuntu/projects/lerobot-fork/src"
E=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/experiments
TREAL=${QUEUE_ROOT_OVERRIDE:-$E/corrected_map_retrain_20261201}
T=$TREAL                                      # the rehearsal points this at $TREAL/rehearsal
SCENE=$ROOT/simulation_code/model/bench_pick_replace_v1_so101_servo_lift100_rel30_m1201/scene_bench_pick_replace_v1.xml
BUDGET=$E/retry_tranche_20261004/budget.json  # ACT arguments: batch 128, bf16, evaluation and scratch save every 2,500 steps
GATE61=$E/act_baseline_redo_20261128/gate.json
SUITE=$TREAL/suite/probe_suite.path
CAP=$TREAL/capture
LOG=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/QUEUE_LOG.txt
[ -n "${QUEUE_ROOT_OVERRIDE:-}" ] && LOG=$QUEUE_ROOT_OVERRIDE/QUEUE_LOG.txt      # a rehearsal writes nothing outside its folder
SELF=$ROOT/simulation_code/queue_corrected_map_retrain_20261201.sh
NOTE=notes/corrected-map-retrain-20261201.md
PREDICTIONS=notes/corrected-map-retrain-20261201-predictions.json
EXPERIMENT=75
TRANCHE=corrected-map-retrain-20261201
TRAINER=${CMR_TRAINER:-$ENVV $PY -u $ROOT/tools/vla_finetune.py --model act}
EVAL=${CMR_EVAL:-$ENVV $PY -u $ROOT/tools/eval_policy.py --kind vla}
SEEDS=(202 101 303)
CELLS=(servo servo_real_like_v1 servo_bench_physics_v2)
DEFAULT_FLAGS="--lr 1e-4 --backbone-lr 1e-5 --kl-weight 10 --steps 40000"
REH=(); EVAL_LIMIT=()                         # filled by the rehearsal only
MARK=$TREAL/rehearsal_passed
HOURS_TRAIN=3.3; HOURS_CELLS=0.3; HOURS_CAPTURE=3.0; HOURS_SUITE=0.1; HOURS_REH=0.3   # CUDA_LAUNCH_BLOCKING doubles a training

die() { echo "queue_corrected_map_retrain: $*" >&2; exit 1; }

settings() {   # the flags for a training, and where they came from
  local flags
  if [ ${#REH[@]} -gt 0 ]; then FLAGS="--lr 1e-4 --backbone-lr 1e-5 --kl-weight 10 --steps 20"; SOURCE="rehearsal"; return; fi
  if flags=$($PY "$ROOT/tools/act_baseline_settings.py" --gate "$GATE61" --flags 2>/dev/null) && [ -n "$flags" ]; then
    FLAGS=$flags; SOURCE="experiment 61's gate ($GATE61)"
  else
    FLAGS=$DEFAULT_FLAGS; SOURCE="today's settings (experiment 61's gate was not written when this training started)"
  fi
}

train() {     # train SEED: one training; skipped when finished, retried up to three more times from the scratch checkpoint
  local seed=${1:?seed} name out rc attempt
  name=act_s$seed; out=$T/runs/$name
  [ -f "$out/result.json" ] && { echo "TRAIN $name: result.json exists, skipped"; return 0; }
  mkdir -p "$out"; settings
  [ -f "$out/settings_source.txt" ] || echo "$FLAGS  <- $SOURCE" > "$out/settings_source.txt"
  FLAGS=$(sed 's/  <- .*//' "$out/settings_source.txt")      # a retry or a resumed job keeps the first attempt's settings
  local cmd=($TRAINER --scene "$SCENE" --output-dir "$out" --data-dirs "$CAP" --seed "$seed" --run-name "cmr-$name" --tranche "$TRANCHE"
             $ACT_ARGS --execs 30 $FLAGS "${REH[@]}")
  for attempt in 1 2 3 4; do
    echo "TRAIN $name attempt $attempt: ${cmd[*]}"
    "${cmd[@]}" 2>&1 | tee -a "$out/train.log"; rc=${PIPESTATUS[0]}
    [ "$rc" = 0 ] && [ -f "$out/result.json" ] && return 0
    echo "[$(date '+%F %T')] attempt $attempt exited $rc; scratch.pt $([ -f "$out/scratch.pt" ] && echo present || echo absent)" | tee -a "$out/retry.log"
  done
  return 1
}

cells() {     # cells SEED: the cells of one trained policy on the 100 placements; finished cells are not run again
  local seed=${1:?seed} name ckpt cell physics out failed=0
  name=act_s$seed; ckpt=$T/runs/$name/model/act.pt
  [ -f "$ckpt" ] || die "no checkpoint for $name ($ckpt)"
  [ -f "$SUITE" ] || die "no evaluation suite ($SUITE); the suite job has not run"
  for cell in "${CELLS[@]}"; do
    out=$T/evals/${name}__$cell
    [ -f "$out/result.json" ] && { echo "CELL ${name}__$cell: result.json exists, skipped"; continue; }
    physics=none; case $cell in servo_*) physics=${cell#servo_} ;; esac
    mkdir -p "$out"
    $EVAL --checkpoint "$ckpt" --scene "$SCENE" --suite "$SUITE" --physics "$physics" --execute 30 "${EVAL_LIMIT[@]}" --output-dir "$out" 2>&1 | tee -a "$out/eval.log"
    [ "${PIPESTATUS[0]}" = 0 ] && [ -f "$out/result.json" ] || { echo "CELL FAILED ${name}__$cell" >&2; failed=1; }
  done
  return $failed
}

stage() {
  local kind=${1:-}; shift || true
  case $kind in
    suite)
      [ -f "$SUITE" ] && { echo "SUITE exists: $(cat "$SUITE")"; exit 0; }
      $ENVV $PY -u "$ROOT/tools/feature_probes.py" suite --scene "$SCENE" --output-dir "$TREAL/suite" --count 100 --seed 41 --workers 10 || exit 1
      [ -f "$SUITE" ] || die "the suite tool did not write $SUITE"
      exit 0 ;;
    capture)
      grep -q '"status": "complete"' "$CAP/progress.json" 2>/dev/null && [ -f "$(dirname "$(cat "$CAP/train_manifest.path")")/images.npy" ] \
        && { echo "the capture is complete already"; exit 0; }
      $ENVV $PY -u "$ROOT/tools/capture_placements.py" --model "$SCENE" --output-dir "$CAP" --count 7200 --suite-seed 17 --frame-row-stride 30 \
        --physics bench_physics_v2 --skip-failed --heldout-seed 8 --workers 10 || exit 1
      [ -f "$(dirname "$(cat "$CAP/train_manifest.path")")/images.npy" ] || die "the capture did not write its images"
      exit 0 ;;
    rehearsal)   # every later path on toy sizes; fails on the first error. Needs the suite; makes its own small capture.
      [ -f "$SUITE" ] || die "no evaluation suite ($SUITE)"
      rm -f "$MARK"; T=$TREAL/rehearsal; rm -rf "$T"; mkdir -p "$T"
      CAP=$T/capture; TRANCHE=$TRANCHE-rehearsal
      $ENVV $PY -u "$ROOT/tools/capture_placements.py" --model "$SCENE" --output-dir "$CAP" --count 48 --suite-seed 17 --frame-row-stride 30 \
        --physics bench_physics_v2 --skip-failed --heldout-seed 8 --workers 6 || exit 1
      REH=(--rehearsal --rollout-limit 1 --episode-limits 40 --batch 8 --micro 8 --eval-every 10 --scratch-every 10)
      EVAL_LIMIT=(--limit 3)
      train 202 && cells 202 || exit 1
      $ENVV $PY -u "$ROOT/tools/corrected_map_report.py" --root "$T" --seeds 202 --rollouts 3 || exit 1
      [ -f "$T/runs/act_s202/metrics.jsonl" ] || echo "NOTE: the trainer wrote no metrics.jsonl (the journal's live charts fall back to train.log)"
      date > "$MARK"; echo "rehearsal complete"; exit 0 ;;
    train)  train "$@"; exit $? ;;
    cells)  cells "$@"; exit $? ;;
    report) [ -f "$MARK" ] || { echo "The rehearsal did not pass, so there is nothing to read: no report." >&2; exit 3; }
            $ENVV $PY -u "$ROOT/tools/corrected_map_report.py" --root "$TREAL"; exit $? ;;
    analysis) [ -f "$MARK" ] || { echo "The rehearsal did not pass, so there is nothing to read: no analysis." >&2; exit 3; }
            exec bash "$ROOT/tools/queue_analysis.sh" --experiment $EXPERIMENT --note $NOTE --dir "$TREAL" --predictions $PREDICTIONS --jobs "${1:-}" ;;
    *) echo "unknown stage '$kind'" >&2; exit 2 ;;
  esac
}

[ -f "$BUDGET" ] || die "missing $BUDGET"
ACT_ARGS=$($PY -c "import json; print(json.load(open('$BUDGET'))['act_ft_args'])" | sed -E 's/--steps [0-9]+ ?//') || die "cannot read act_ft_args from $BUDGET"
if [ "${1:-}" = "--stage" ]; then shift; stage "$@"; fi

DRY=0; JSON=0; FRONT=0
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1; shift ;;
    --json) JSON=1; shift ;;
    --front) FRONT=1; shift ;;
    *) die "unknown argument $1" ;;
  esac
done
[ -f "$SCENE" ] || die "missing $SCENE"
for f in "$ROOT/$NOTE" "$ROOT/$PREDICTIONS" "$ROOT/tools/corrected_map_report.py"; do
  [ -f "$f" ] || { [ $DRY = 1 ] && echo "(dry run) WARNING: missing $f; a real call stops here" >&2 || die "missing $f"; }
done
if [ $DRY = 1 ] && [ $JSON = 1 ]; then
  n=${#SEEDS[@]}
  $PY - <<EOF
import json
n = $n
stages = [dict(name="Test placements (100, teacher-screened)", jobs=1, hours=$HOURS_SUITE),
          dict(name="Rehearsal on toy sizes", jobs=1, hours=$HOURS_REH),
          dict(name="Record 7,200 placements on the corrected scene", jobs=1, hours=$HOURS_CAPTURE),
          dict(name="Train three seeds", jobs=n, hours=round(n * $HOURS_TRAIN, 1)),
          dict(name="Score each on three test conditions", jobs=n, hours=round(n * $HOURS_CELLS, 1)),
          dict(name="Report", jobs=1, hours=0.0)]       # the analysis job comes after these and is not counted
print("@@plan " + json.dumps(dict(jobs=sum(s["jobs"] for s in stages), gpu_hours=round(sum(s["hours"] for s in stages), 1), stages=stages,
      results="${TREAL#$ROOT/}", wandb_group="$TRANCHE", run_names=["act_s" + s for s in "${SEEDS[*]}".split()])))
EOF
  exit 0
fi
exec 3>&1
COUNTER=$(mktemp); echo 0 > "$COUNTER"; trap 'rm -f "$COUNTER"' EXIT
IDS=()
q() {   # q <label> [-D id] command...: prints the new job's id. A dry run prints the tsp command and a made-up id (D1, D2, ..)
  local label=$1; shift
  local dep=()
  if [ "$1" = "-D" ]; then [ -n "$2" ] && dep=(-D "$2"); shift 2; fi
  if [ $DRY = 1 ]; then
    local n=$(( $(cat "$COUNTER") + 1 )); echo $n > "$COUNTER"
    echo "tsp -L $label ${dep[*]} $*  # -> D$n" >&3; echo "D$n"; return
  fi
  tsp -L "$label" "${dep[@]}" "$@"
}
[ $DRY = 1 ] || mkdir -p "$TREAL"
me() { echo bash "$SELF" --stage "$@"; }

# The rehearsal runs before the three-hour capture, and everything hangs on it (tsp takes one -D per job).
FIRST=$(q cmr-suite $(me suite)); IDS+=("$FIRST")
GATE=$(q cmr-rehearsal -D "$FIRST" $(me rehearsal)); IDS+=("$GATE")
CAPJOB=$(q cmr-capture -D "$GATE" $(me capture)); IDS+=("$CAPJOB")
LAST=$CAPJOB
for seed in "${SEEDS[@]}"; do
  j=$(q "cmr-train-s$seed" -D "$CAPJOB" $(me train "$seed")); IDS+=("$j")
  LAST=$(q "cmr-cells-s$seed" -D "$j" $(me cells "$seed")); IDS+=("$LAST")
done
REPORT=$(q cmr-report -D "$CAPJOB" $(me report)); IDS+=("$REPORT")
ANALYSIS=$(q analysis $(me analysis "$FIRST-$REPORT")); IDS+=("$ANALYSIS")
if [ $FRONT = 1 ] && [ $DRY = 0 ]; then      # tsp -u puts one job at the head of the queue: last job first keeps the order
  for (( i=${#IDS[@]}-1; i>=0; i-- )); do tsp -u "${IDS[$i]}" >/dev/null; done
fi
MSG="corrected-map retrain (experiment 75) queued$([ $FRONT = 1 ] && echo ' at the FRONT'): suite $FIRST, capture $CAPJOB, rehearsal gate $GATE, ${#SEEDS[@]} trainings with cells (the last $LAST), report $REPORT, analysis $ANALYSIS"
if [ $DRY = 1 ]; then echo "(dry run) $MSG"; else echo "[$(date '+%F %T')] $MSG" | tee -a "$LOG"; fi
echo "QUEUED_JOBS=$FIRST-$REPORT"
echo "ANALYSIS_JOB=$ANALYSIS"
