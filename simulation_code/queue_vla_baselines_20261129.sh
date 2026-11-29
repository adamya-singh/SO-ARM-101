#!/usr/bin/env bash
# Experiments 71 and 72: the SmolVLA and pi0.5 baselines, tuned the way the ACT was in experiment 61 (2026-11-29,
# notes/smolvla-baseline-20261129.md, notes/pi05-baseline-20261129.md). A redo of experiment 56, which trained each of
# them once, on one seed, with settings carried over from October, to a length that fitted a night.
#
# One script for both; the first argument is the model.
#   smolvla  learning rate {3e-5, 1e-4, 3e-4} x batch {32, 64}, 60,000 steps; length check at 120,000   (experiment 71)
#   pi05     learning rate {1e-5, 2.5e-5, 6e-5} x {LoRA adapters + action expert, action expert alone}, 20,000 steps;
#            length check at 40,000                                                                      (experiment 72)
#   sweep    the 6 settings on seeds 202, 101, 303 (18 trainings) on offset_prevcmd_20261118/capture_v2, slow-release
#            100 mm lift scene: experiment 61's data and scene
#   cells    every trained policy: servo, real_like_v1, real_like_offset_v1, bench_physics_v2 at execute 30 on experiment
#            61's 100 unseen placements (its suite, seed 41), one process (tools/eval_policy.py)
#   select   tools/vla_baseline_select.py --stage sweep: experiment 61's rule picks the setting -> selection.json
#   length   the chosen setting at twice the steps, three seeds, same cells; --stage length picks the length
#   report   --stage report: the chosen policy beside experiment 61's chosen ACT -> report.json
#   analysis tools/queue_analysis.sh, last and without a dependency
#
# Everything is queued by ONE call per model. The length jobs do not know their setting when they are queued: each is
# `this script <model> --stage ...` and reads selection.json when it starts. Order in the queue is what puts the selection
# after the sweep (one job at a time); a selection that starts before its runs exist fails by itself.
# A training job whose result file exists is skipped; one that exits non-zero is retried once by the wrapper, which
# resumes from scratch.pt, and says so in runs/<name>/retry.log.
#
#   simulation_code/queue_vla_baselines_20261129.sh <smolvla|pi05> [--dry-run] [--after <tsp id>]
#   simulation_code/queue_vla_baselines_20261129.sh <smolvla|pi05> --stage <rehearsal | train KIND.. | cells KIND.. | select sweep|length | report | analysis IDS>
#       KIND.. is `sweep <setting> <seed>` or `length <seed>`
# Test hooks (CPU checks of the wrappers only): VB_ROOT (results folder), VB_TRAINER, VB_EVAL (the two commands).
set -uo pipefail
ROOT=/home/win10ubuntu/projects/SO-ARM-101
PY=/home/win10ubuntu/miniforge3/envs/lerobot/bin/python
PY05=/home/win10ubuntu/miniforge3/envs/lerobot-pi05/bin/python   # its editable installs point at an old checkout: both packages come from PYTHONPATH
ENVV="env PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONPATH=$ROOT/src:/home/win10ubuntu/projects/lerobot-fork/src"
E=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/experiments
CAP=$E/offset_prevcmd_20261118/capture_v2     # 7,150 placements, a frame every 30 actions, servo strength drawn per episode
REL30=$ROOT/simulation_code/model/bench_pick_replace_v1_so101_servo_lift100_rel30/scene_bench_pick_replace_v1.xml
SUITE=$E/act_baseline_redo_20261128/suite/probe_suite.path    # experiment 61's 100 teacher-screened placements on this scene
LOG=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/QUEUE_LOG.txt
SELF=$ROOT/simulation_code/queue_vla_baselines_20261129.sh
SEEDS=(202 101 303)
CELLS=(servo servo_real_like_v1 servo_real_like_offset_v1 servo_bench_physics_v2)
REH=(); EVAL_LIMIT=(); SIZES=()               # filled by the rehearsal only

die() { echo "queue_vla_baselines: $*" >&2; exit 1; }
MODEL=${1:-}; shift || true
case $MODEL in
  smolvla) EXPERIMENT=71; TAG=svb; STEPS=60000; LONG=120000; RESULT=result.json; CKPT=smolvla.pt; EVERY=2500
           NOTE=notes/smolvla-baseline-20261129.md; TRANCHE=smolvla-baseline-20261129; FOLDER=smolvla_baseline_20261129; EVALPY=$PY
           TRAINER=${VB_TRAINER:-$ENVV $PY -u $ROOT/tools/vla_finetune.py --model smolvla --scene $REL30 --tranche $TRANCHE --loader-threads 6} ;;
  pi05)    EXPERIMENT=72; TAG=p5b; STEPS=20000; LONG=40000; RESULT=pi05_result.json; CKPT=pi05.pt; EVERY=1000
           NOTE=notes/pi05-baseline-20261129.md; TRANCHE=pi05-baseline-20261129; FOLDER=pi05_baseline_20261129; EVALPY=$PY05
           TRAINER=${VB_TRAINER:-$ENVV $PY05 -u $ROOT/tools/pi05_finetune.py --model $REL30} ;;
  *) die "the first argument is the model: smolvla or pi05" ;;
esac
PREDICTIONS=${NOTE%.md}-predictions.json
TREAL=${VB_ROOT:-$E/$FOLDER}
T=$TREAL                                      # the rehearsal points this at $TREAL/rehearsal
MARK=$TREAL/rehearsal_passed                  # written by a rehearsal that passed; the report and the analysis need it
EVAL=${VB_EVAL:-$ENVV $EVALPY -u $ROOT/tools/eval_policy.py --kind vla}
selector() { $ENVV $PY -u "$ROOT/tools/vla_baseline_select.py" --model "$MODEL" --experiment "$EXPERIMENT" --root "$T" "$@"; }
SETTINGS=($($PY "$ROOT/tools/vla_baseline_select.py" --model "$MODEL" --list)) || die "cannot list the settings"
[ ${#SETTINGS[@]} = 6 ] || die "expected 6 settings, got ${#SETTINGS[@]}"

resolve() {   # resolve <sweep SETTING SEED | length SEED>: sets NAME SETTING RSTEPS SEED FLAGS
  local kind=${1:-}
  case $kind in
    sweep)  SETTING=${2:?setting}; SEED=${3:?seed}; RSTEPS=$STEPS ;;
    length) SEED=${2:?seed}; RSTEPS=$LONG
            SETTING=$(selector --print sweep) || die "the sweep has not been selected, so the length run has no setting" ;;
    *) die "unknown run kind '$kind'" ;;
  esac
  FLAGS=$($PY "$ROOT/tools/vla_baseline_select.py" --model "$MODEL" --flags "$SETTING") || die "'$SETTING' is not a $MODEL setting"
  NAME=${SETTING}_steps${RSTEPS}_s$SEED
}

train() {     # train KIND..: one training; skipped when finished, retried once from the scratch checkpoint when it fails
  resolve "$@"
  local out=$T/runs/$NAME rc where
  [ -f "$out/$RESULT" ] && { echo "TRAIN $NAME: $RESULT exists, skipped"; return 0; }
  mkdir -p "$out"
  local cmd=($TRAINER --output-dir "$out" --data-dirs "$CAP" --seed "$SEED" --run-name "$TAG-$NAME" --execs 30 --steps "$RSTEPS"
             --eval-every "$EVERY" --scratch-every "$EVERY" $FLAGS "${REH[@]}")
  echo "TRAIN $NAME: ${cmd[*]}"
  "${cmd[@]}" 2>&1 | tee -a "$out/train.log"; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] && [ -f "$out/$RESULT" ] && return 0
  where=$($PY -c "import json; print(json.load(open('$out/progress.json')).get('step', 0))" 2>/dev/null || echo unknown)
  echo "[$(date '+%F %T')] attempt 1 exited $rc at step $where; scratch.pt $([ -f "$out/scratch.pt" ] && echo present || echo absent). Retrying once: the trainer resumes from scratch.pt if it is there, else from step 0." | tee -a "$out/retry.log"
  "${cmd[@]}" 2>&1 | tee -a "$out/train.log"; rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] && [ ! -f "$out/$RESULT" ] && rc=1
  echo "[$(date '+%F %T')] attempt 2 exited $rc$([ "$rc" = 0 ] && echo ': finished' || echo ': FAILED, not retried again')" | tee -a "$out/retry.log"
  return "$rc"
}

cells() {     # cells KIND..: the four cells of one trained policy on the 100 placements; finished cells are not run again
  resolve "$@"
  local ckpt=$T/runs/$NAME/model/$CKPT cell physics out failed=0
  [ -f "$ckpt" ] || die "no checkpoint for $NAME ($ckpt)"
  for cell in "${CELLS[@]}"; do
    out=$T/evals/${NAME}__$cell
    [ -f "$out/result.json" ] && { echo "CELL ${NAME}__$cell: result.json exists, skipped"; continue; }
    physics=none; case $cell in servo_*) physics=${cell#servo_} ;; esac
    mkdir -p "$out"
    $EVAL --checkpoint "$ckpt" --scene "$REL30" --suite "$SUITE" --physics "$physics" --execute 30 "${EVAL_LIMIT[@]}" --output-dir "$out" 2>&1 | tee -a "$out/eval.log"
    [ "${PIPESTATUS[0]}" = 0 ] && [ -f "$out/result.json" ] || { echo "CELL FAILED ${NAME}__$cell" >&2; failed=1; }
  done
  return $failed
}

stage() {
  local kind=${1:-}; shift || true
  case $kind in
    rehearsal)   # every path of the queue on toy sizes, under rehearsal/ (nothing in it may be quoted); fails on the first error
      local s first t0
      rm -f "$MARK"; T=$TREAL/rehearsal; rm -rf "$T"; mkdir -p "$T"
      SEEDS=(202); SETTINGS=("${SETTINGS[2]}" "${SETTINGS[5]}")   # the current settings and the highest rate with the other choice
      if [ "$MODEL" = smolvla ]; then STEPS=20; LONG=40; REH=(--rehearsal --rollout-limit 1 --eval-every 10 --scratch-every 10)
      else STEPS=8; LONG=16; REH=(--rehearsal --rollout-limit 1 --eval-every 8 --scratch-every 8); fi
      EVAL_LIMIT=(--limit 3)
      SIZES=(--seeds 202 --rollouts 3 --steps $STEPS --long-steps $LONG)
      for s in "${SETTINGS[@]}"; do
        t0=$(date +%s); train sweep "$s" 202 || exit 1
        echo "REHEARSAL: training $s for $STEPS steps took $(( $(date +%s) - t0 )) s, start-up, held-out scoring and one rollout included"
        cells sweep "$s" 202 || exit 1
      done
      selector --stage sweep --settings "${SETTINGS[@]}" "${SIZES[@]}" || exit 1
      train length 202 && cells length 202 || exit 1
      selector --stage length "${SIZES[@]}" || exit 1
      selector --stage report "${SIZES[@]}" || exit 1
      [ -s "$T/report.json" ] || die "the report was not written"
      # one whole 100-placement cell under physics, for the measured seconds per cell (the policy is a toy)
      first=${SETTINGS[0]}_steps${STEPS}_s202
      mkdir -p "$T/timing"
      $EVAL --checkpoint "$T/runs/$first/model/$CKPT" --scene "$REL30" --suite "$SUITE" --physics real_like_v1 --execute 30 \
        --output-dir "$T/timing/full_cell__servo_real_like_v1" || exit 1
      $PY -c "import json; r=json.load(open('$T/timing/full_cell__servo_real_like_v1/result.json')); assert r['rollouts'] == 100, r['rollouts']; print(f\"REHEARSAL: one 100-placement cell took {r['seconds']} s\")" || exit 1
      date > "$MARK"; echo "rehearsal complete"; exit 0 ;;
    train)  train "$@"; exit $? ;;
    cells)  cells "$@"; exit $? ;;
    select) case ${1:-} in
              sweep)  selector --stage sweep; exit $? ;;
              length) selector --stage length; exit $? ;;
              *) die "select needs sweep or length" ;;
            esac ;;
    report) [ -f "$MARK" ] || { echo "The rehearsal did not pass, so there is nothing to read: no report." >&2; exit 3; }
            selector --stage report; exit $? ;;
    analysis) [ -f "$MARK" ] || { echo "The rehearsal did not pass, so there is nothing to read: no analysis." >&2; exit 3; }
            exec bash "$ROOT/tools/queue_analysis.sh" --experiment $EXPERIMENT --note $NOTE --dir "$TREAL" --predictions $PREDICTIONS --jobs "${1:-}" ;;
    *) echo "unknown stage '$kind'" >&2; exit 2 ;;
  esac
}

for f in "$REL30" "$SUITE" "$CAP/train_manifest.path" "$CAP/heldout_manifest.path" "$CAP/heldout_suite.path" \
         "$(dirname "$(cat "$CAP/train_manifest.path")")/images.npy"; do
  [ -f "$f" ] || die "missing $f"
done
if [ "${1:-}" = "--stage" ]; then shift; stage "$@"; fi

DRY=0; AFTER=""
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1; shift ;;
    --after) AFTER=${2:?--after needs a tsp id}; shift 2 ;;
    *) die "unknown argument $1" ;;
  esac
done
for f in "$ROOT/$NOTE" "$ROOT/$PREDICTIONS"; do   # the analysis job needs both when it runs
  [ -f "$f" ] || { [ $DRY = 1 ] && echo "(dry run) WARNING: missing $f; a real call stops here" >&2 || die "missing $f"; }
done
exec 3>&1
COUNTER=$(mktemp); echo 0 > "$COUNTER"; trap 'rm -f "$COUNTER"' EXIT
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
me() { echo bash "$SELF" "$MODEL" --stage "$@"; }

GATE=$(q $TAG-rehearsal -D "$AFTER" $(me rehearsal))
N_TRAIN=0; N_CELLS=0; LASTJOB=""
pair() {   # pair <label> <dep> <run folder name, or "" when it is not known yet> KIND..: the training, then its cells
  local label=$1 dep=$2 name=$3 j c done=1; shift 3
  j=$dep
  if [ -z "$name" ] || [ ! -f "$TREAL/runs/$name/$RESULT" ]; then
    j=$(q "$TAG-train-$label" -D "$dep" $(me train "$@")); N_TRAIN=$((N_TRAIN + 1))
  fi
  for c in "${CELLS[@]}"; do [ -n "$name" ] && [ -f "$TREAL/evals/${name}__$c/result.json" ] || done=0; done
  if [ $done = 0 ]; then LASTJOB=$(q "$TAG-cells-$label" -D "$j" $(me cells "$@")); N_CELLS=$((N_CELLS + 1)); fi
}
for seed in "${SEEDS[@]}"; do
  for s in "${SETTINGS[@]}"; do pair "${s}_s$seed" "$GATE" "${s}_steps${STEPS}_s$seed" sweep "$s" "$seed"; done
done
SWEEP="$N_TRAIN trainings, $N_CELLS cell jobs"; N_TRAIN=0; N_CELLS=0
SEL1=$(q $TAG-select-sweep -D "$GATE" $(me select sweep))
for seed in "${SEEDS[@]}"; do pair "length_s$seed" "$SEL1" "" length "$seed"; done
SEL2=$(q $TAG-select-length -D "$SEL1" $(me select length))
REPORT=$(q $TAG-report -D "$SEL2" $(me report))
ANALYSIS=$(q analysis $(me analysis "$GATE-$REPORT"))
MSG="$MODEL baseline (experiment $EXPERIMENT) queued: rehearsal gate $GATE${AFTER:+ (after $AFTER)}, sweep $SWEEP, select $SEL1, length $N_TRAIN trainings, $N_CELLS cell jobs (the last $LASTJOB), select $SEL2, report $REPORT, analysis $ANALYSIS"
if [ $DRY = 1 ]; then echo "(dry run) $MSG"; else echo "[$(date '+%F %T')] $MSG" | tee -a "$LOG"; fi
echo "REHEARSAL_JOB=$GATE"
