#!/usr/bin/env bash
# Experiment 61: the tuned ACT baseline, done properly (2026-11-28, notes/act-baseline-redo-20261128.md).
# A full redo of experiment 51 (queue_offset_prevcmd_20261118.sh), which ranked 8 settings at 15,000 steps on one seed.
#
#   sweep    18 settings = learning rate {3e-5, 1e-4, 3e-4} x backbone rate {1e-5, 3e-5, 1e-4} x KL weight {1, 10}, each at
#            40,000 steps on seeds 202, 101, 303 (54 trainings) on offset_prevcmd_20261118/capture_v2, slow-release scene
#   cells    every trained policy: servo, real_like_v1, real_like_offset_v1, bench_physics_v2 at execute 30, on 100 unseen
#            placements each (the suite job below), one process (tools/eval_policy.py)
#   select   tools/act_baseline_select.py --stage sweep: the pre-registered rule picks the setting -> selection.json
#   length   the chosen setting at 80,000 steps, three seeds, same cells; --stage length picks 40,000 or 80,000
#   arms     prev (--prev-commands 3) on the chosen setting and length, three seeds; base is the chosen setting's own runs
#            (3 new trainings). The two joint-offset arms (off, offprev: capture_v3, readings-only offsets) were WITHDRAWN on
#            2026-11-29, before any of them ran: experiment 60 showed that an offset on the readings alone is not the real
#            arm's case. Their replacement (a teacher-label arm on a shifted true start pose) is designed in the note and is
#            not queued by this script yet. capture_v3 was recorded (job 291) and is left on disk, unused.
#   report   tools/act_baseline_report.py -> matrix.json;  gate: tools/act_baseline_gate.py -> gate.json
#   analysis tools/queue_analysis.sh, last and without a dependency
#
# Everything is queued by ONE call. The jobs after the selection do not know their settings when they are queued: each is
# `this script --stage ...` and reads selection.json when it starts. That is why the gate job's id is known at once
# (last line of output: GATE_JOB=<id>) and the next experiment can be chained to it.
# Order in the queue is what puts the selection after the sweep (tsp here takes one -D id per job and runs one job at a
# time); a selection that starts before its runs exist fails by itself and everything after it is skipped.
#
# CUDA_LAUNCH_BLOCKING=0 default again since 2026-12-01 (ABR_CUDA_BLOCKING=1 turns it back on) after the root cause of
# the post-2026-11-30 "CUDA error: unknown error" crashes was fixed in the trainer: bounded-cache pread for images.npy
# (PreadNpyFrames + POSIX_FADV_DONTNEED), subprocess manifest parsing (eliminating the ~4.5 GB heap leak), a single
# reused pinned staging buffer in frames_to_tensor (non_blocking=False, bounding async queue depth to 1 step), 4 inductor
# compile workers instead of 16, and CUDA sync before scratch.pt CPU copy. Keeps full SPEED_SWITCHES throughput (~950-1000
# samples/s). A training job whose result.json exists is skipped; one that exits non-zero is retried by the wrapper, up to
# ABR_ATTEMPTS (4) attempts in all, each resuming from scratch.pt (written every 2,500 steps); runs/<name>/retry.log logs it.
#
# The 100 placements: feature_probes_20261118's suite (seed 31) was screened on the 30 mm lift scenes; on the 100 mm
# lift scene the teacher completes 80 of them (cells/teacher__so101_servo_lift100). So the first job screens a new
# suite on this scene with the teacher: seed 41, which no capture, held-out or probe suite uses.
#
#   simulation_code/queue_act_baseline_redo_20261128.sh [--dry-run] [--after <tsp id>]
#   simulation_code/queue_act_baseline_redo_20261128.sh --stage <suite | rehearsal | train KIND.. | cells KIND.. | select sweep|length | report | gate>
#       KIND.. is `sweep <setting> <seed>`, `length <seed>` or `arm prev <seed>`
# Test hooks (CPU checks of the wrappers only): ABR_ROOT (results folder), ABR_TRAINER, ABR_EVAL (the two commands).
set -uo pipefail
ROOT=/home/win10ubuntu/projects/SO-ARM-101
PY=/home/win10ubuntu/miniforge3/envs/lerobot/bin/python
ENVV="env PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONPATH=$ROOT/src:/home/win10ubuntu/projects/lerobot-fork/src"
E=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/experiments
TREAL=${ABR_ROOT:-$E/act_baseline_redo_20261128}
T=$TREAL                                      # the rehearsal points this at $TREAL/rehearsal
SRC=$E/offset_prevcmd_20261118                # experiment 51's captures: capture_v2 (physics v2), capture_v3 (v2 + joint offsets)
REL30=$ROOT/simulation_code/model/bench_pick_replace_v1_so101_servo_lift100_rel30/scene_bench_pick_replace_v1.xml
BUDGET=$E/retry_tranche_20261004/budget.json  # ACT arguments: batch 128, bf16, evaluation and scratch save every 2,500 steps
SUITE=$TREAL/suite/probe_suite.path           # written by the suite job: 100 teacher-screened placements on this scene
SUITE_SEED=41
LOG=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/QUEUE_LOG.txt
SELF=$ROOT/simulation_code/queue_act_baseline_redo_20261128.sh
NOTE=notes/act-baseline-redo-20261128.md
PREDICTIONS=notes/act-baseline-redo-20261128-predictions.json
EXPERIMENT=61
TRANCHE=act-baseline-redo-20261128
TRAINER=${ABR_TRAINER:-$ENVV $PY -u $ROOT/tools/vla_finetune.py --model act}
EVAL=${ABR_EVAL:-$ENVV $PY -u $ROOT/tools/eval_policy.py --kind vla}
SEEDS=(202 101 303)
SETTINGS=()
for lr in 3e-5 1e-4 3e-4; do for bb in 1e-5 3e-5 1e-4; do for kl in 1 10; do SETTINGS+=("lr${lr}_bb${bb}_kl${kl}"); done; done; done
STEPS=40000; LONG=80000
CELLS=(servo servo_real_like_v1 servo_real_like_offset_v1 servo_bench_physics_v2)
ARMS=(prev)                                   # off and offprev withdrawn 2026-11-29 (see the header)
REH=(); EVAL_LIMIT=(); SIZES=()               # filled by the rehearsal only
V3=$TREAL/capture_v3                          # recorded again here: experiment 51's capture_v3 has lost its 22 GB image file
MARK=$TREAL/rehearsal_passed                  # written by a rehearsal that passed; the report, gate and analysis need it
LADDER=$E/scaling_ladder_20260910

die() { echo "queue_act_baseline_redo: $*" >&2; exit 1; }
tool() { local name=$1; shift; $ENVV $PY -u "$ROOT/tools/$name" --root "$T" "$@"; }
selector() { tool act_baseline_select.py "$@"; }

resolve() {   # resolve <sweep SETTING SEED | length SEED | arm ARM SEED>: sets NAME SETTING RSTEPS SEED CAP EXTRA LR BB KL
  local kind=${1:-} arm="" a b c
  EXTRA=(); CAP=$SRC/capture_v2
  case $kind in
    sweep)  SETTING=${2:?setting}; SEED=${3:?seed}; RSTEPS=$STEPS ;;
    length) SEED=${2:?seed}; RSTEPS=$LONG
            SETTING=$(selector --print sweep) || die "the sweep has not been selected, so the length run has no setting" ;;
    arm)    arm=${2:?arm}; SEED=${3:?seed}
            read -r SETTING RSTEPS <<<"$(selector --print final)"
            [ -n "${SETTING:-}" ] && [ -n "${RSTEPS:-}" ] || die "the length has not been selected, so the 2x2 has no setting"
            case $arm in prev) EXTRA=(--prev-commands 3) ;;
              off|offprev) die "arm $arm was withdrawn on 2026-11-29 (readings-only offsets; see $NOTE)" ;;
              *) die "unknown arm $arm" ;; esac ;;
    *) die "unknown run kind '$kind'" ;;
  esac
  IFS=_ read -r a b c <<<"$SETTING"
  LR=${a#lr}; BB=${b#bb}; KL=${c#kl}
  [ "lr${LR}_bb${BB}_kl${KL}" = "$SETTING" ] && [ -n "$LR" ] && [ -n "$BB" ] && [ -n "$KL" ] || die "'$SETTING' is not a setting name"
  NAME=${SETTING}_steps${RSTEPS}${arm:+_$arm}_s$SEED
}

train() {     # train KIND..: one training; skipped when finished, retried once from the scratch checkpoint when it fails
  resolve "$@"
  local out=$T/runs/$NAME rc where attempt=1 attempts=${ABR_ATTEMPTS:-4}
  [ -f "$out/result.json" ] && { echo "TRAIN $NAME: result.json exists, skipped"; return 0; }
  mkdir -p "$out"
  local cmd=(env CUDA_LAUNCH_BLOCKING=${ABR_CUDA_BLOCKING:-0} $TRAINER --scene "$REL30" --output-dir "$out" --data-dirs "$CAP" --seed "$SEED" --run-name "abr-$NAME" --tranche "$TRANCHE"
             $ACT_ARGS --execs 30 --steps "$RSTEPS" --lr "$LR" --backbone-lr "$BB" --kl-weight "$KL" "${EXTRA[@]}" "${REH[@]}")
  echo "TRAIN $NAME: ${cmd[*]}"
  while :; do
    "${cmd[@]}" 2>&1 | tee -a "$out/train.log"; rc=${PIPESTATUS[0]}
    [ "$rc" = 0 ] && [ ! -f "$out/result.json" ] && rc=1
    [ "$rc" = 0 ] && { [ $attempt = 1 ] || echo "[$(date '+%F %T')] attempt $attempt exited 0: finished" | tee -a "$out/retry.log"; return 0; }
    where=$($PY -c "import json; print(json.load(open('$out/progress.json')).get('step', 0))" 2>/dev/null || echo unknown)
    if [ $attempt -ge $attempts ]; then
      echo "[$(date '+%F %T')] attempt $attempt exited $rc at step $where: FAILED, not retried again" | tee -a "$out/retry.log"; break
    fi
    echo "[$(date '+%F %T')] attempt $attempt exited $rc at step $where; scratch.pt $([ -f "$out/scratch.pt" ] && echo present || echo absent). Retrying (attempt $((attempt + 1)) of $attempts) after 60 s: the trainer resumes from scratch.pt if it is there, else from step 0." | tee -a "$out/retry.log"
    attempt=$((attempt + 1)); sleep 60
  done
  return "$rc"
}

cells() {     # cells KIND..: the four cells of one trained policy on the 100 placements; finished cells are not run again
  resolve "$@"
  local ckpt=$T/runs/$NAME/model/act.pt cell physics out failed=0
  [ -f "$ckpt" ] || die "no checkpoint for $NAME ($ckpt)"
  [ -f "$SUITE" ] || die "no evaluation suite ($SUITE); the suite job has not run"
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
    suite)
      [ -f "$SUITE" ] && { echo "SUITE exists: $(cat "$SUITE")"; exit 0; }
      $ENVV $PY -u "$ROOT/tools/feature_probes.py" suite --scene "$REL30" --output-dir "$TREAL/suite" --count 100 --seed $SUITE_SEED --workers 10 || exit 1
      [ -f "$SUITE" ] || die "the suite tool did not write $SUITE"
      exit 0 ;;
    capture_v3)  # physics v2 plus joint offsets of up to 3 degrees, recorded exactly as experiment 51 recorded its capture_v3
      grep -q '"status": "complete"' "$V3/progress.json" 2>/dev/null && [ -f "$(dirname "$(cat "$V3/train_manifest.path")")/images.npy" ] \
        && { echo "capture_v3 is complete already"; exit 0; }
      $ENVV $PY -u "$ROOT/tools/capture_placements.py" --model "$REL30" --output-dir "$V3" --count 7200 --suite-seed 17 --frame-row-stride 30 \
        --physics bench_physics_v3 --skip-failed --heldout-suite "$(cat "$LADDER/heldout_suite.path")" --heldout-from "$LADDER" --workers 10 || exit 1
      [ -f "$(dirname "$(cat "$V3/train_manifest.path")")/images.npy" ] || die "the capture did not write its images"
      exit 0 ;;
    rehearsal)   # every path of the queue on toy sizes, under rehearsal/ (nothing in it may be quoted); fails on the first error
      [ -f "$SUITE" ] || die "no evaluation suite ($SUITE)"
      local real_gate_before=absent s arm flags
      [ -e "$TREAL/gate.json" ] && real_gate_before=$(sha256sum < "$TREAL/gate.json")
      rm -f "$MARK"; T=$TREAL/rehearsal; rm -rf "$T"; mkdir -p "$T"
      SEEDS=(202); STEPS=20; LONG=40; SETTINGS=(lr1e-4_bb1e-5_kl10 lr3e-4_bb1e-4_kl1); TRANCHE=$TRANCHE-rehearsal
      REH=(--rehearsal --rollout-limit 1 --episode-limits 40 --batch 8 --micro 8 --eval-every 10 --scratch-every 10)
      EVAL_LIMIT=(--limit 3)
      SIZES=(--seeds 202 --rollouts 3)
      for s in "${SETTINGS[@]}"; do train sweep "$s" 202 && cells sweep "$s" 202 || exit 1; done
      selector --stage sweep --settings "${SETTINGS[@]}" --steps $STEPS "${SIZES[@]}" || exit 1
      train length 202 && cells length 202 || exit 1
      selector --stage length --steps $STEPS --long-steps $LONG "${SIZES[@]}" || exit 1
      for arm in "${ARMS[@]}"; do train arm "$arm" 202 && cells arm "$arm" 202 || exit 1; done
      tool act_baseline_report.py "${SIZES[@]}" || exit 1
      tool act_baseline_gate.py || exit 1
      flags=$($PY "$ROOT/tools/act_baseline_settings.py" --gate "$T/gate.json" --flags) || exit 1
      echo "rehearsal gate flags: $flags"
      [[ "$flags" =~ ^--lr\ [0-9.e-]+\ --backbone-lr\ [0-9.e-]+\ --kl-weight\ [0-9.e+-]+\ --steps\ [0-9]+$ ]] || die "the settings tool printed '$flags'"
      [ "$real_gate_before" = "$([ -e "$TREAL/gate.json" ] && sha256sum < "$TREAL/gate.json" || echo absent)" ] || die "the rehearsal touched the real gate.json"
      # one whole 100-placement cell under physics, for the measured seconds per cell (the policy is a 20-step toy)
      mkdir -p "$T/timing"
      $EVAL --checkpoint "$T/runs/lr1e-4_bb1e-5_kl10_steps20_s202/model/act.pt" --scene "$REL30" --suite "$SUITE" --physics real_like_v1 --execute 30 \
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
            tool act_baseline_report.py; exit $? ;;
    gate)   [ -f "$MARK" ] || { echo "The rehearsal did not pass, so there is nothing to read: no gate." >&2; exit 3; }
            tool act_baseline_gate.py; exit $? ;;
    analysis) [ -f "$MARK" ] || { echo "The rehearsal did not pass, so there is nothing to read: no analysis." >&2; exit 3; }
            exec bash "$ROOT/tools/queue_analysis.sh" --experiment $EXPERIMENT --note $NOTE --dir "$TREAL" --predictions $PREDICTIONS --jobs "${1:-}" ;;
    *) echo "unknown stage '$kind'" >&2; exit 2 ;;
  esac
}

[ -f "$BUDGET" ] || die "missing $BUDGET"
ACT_ARGS=$($PY -c "import json; print(json.load(open('$BUDGET'))['act_ft_args'])") || die "cannot read act_ft_args from $BUDGET"
if [ "${1:-}" = "--stage" ]; then shift; stage "$@"; fi

DRY=0; AFTER=""
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1; shift ;;
    --after) AFTER=${2:?--after needs a tsp id}; shift 2 ;;
    *) die "unknown argument $1" ;;
  esac
done
for f in "$REL30" "$SRC/capture_v2/train_manifest.path" "$SRC/capture_v2/heldout_manifest.path" "$SRC/capture_v2/heldout_suite.path" \
         "$(dirname "$(cat "$SRC/capture_v2/train_manifest.path")")/images.npy" "$LADDER/heldout_suite.path"; do
  [ -f "$f" ] || die "missing $f"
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
me() { echo bash "$SELF" --stage "$@"; }

FIRST=$(q abr-suite -D "$AFTER" $(me suite))
CAPV3=$(q abr-capture_v3 -D "$FIRST" $(me capture_v3))
GATE=$(q abr-rehearsal -D "$CAPV3" $(me rehearsal))
N_TRAIN=0; N_CELLS=0; LASTJOB=""
pair() {   # pair <label> <dep> <run folder name, or "" when it is not known yet> KIND..: the training, then its cells
  local label=$1 dep=$2 name=$3 j c done=1; shift 3
  j=$dep
  if [ -z "$name" ] || [ ! -f "$TREAL/runs/$name/result.json" ]; then
    j=$(q "abr-train-$label" -D "$dep" $(me train "$@")); N_TRAIN=$((N_TRAIN + 1))
  fi
  for c in "${CELLS[@]}"; do [ -n "$name" ] && [ -f "$TREAL/evals/${name}__$c/result.json" ] || done=0; done
  if [ $done = 0 ]; then LASTJOB=$(q "abr-cells-$label" -D "$j" $(me cells "$@")); N_CELLS=$((N_CELLS + 1)); fi
}
for seed in "${SEEDS[@]}"; do
  for s in "${SETTINGS[@]}"; do pair "${s}_s$seed" "$GATE" "${s}_steps${STEPS}_s$seed" sweep "$s" "$seed"; done
done
SWEEP="$N_TRAIN trainings, $N_CELLS cell jobs"; N_TRAIN=0; N_CELLS=0
SEL1=$(q abr-select-sweep -D "$GATE" $(me select sweep))
for seed in "${SEEDS[@]}"; do pair "length_s$seed" "$SEL1" "" length "$seed"; done
LENGTH="$N_TRAIN trainings, $N_CELLS cell jobs"; N_TRAIN=0; N_CELLS=0
SEL2=$(q abr-select-length -D "$SEL1" $(me select length))
for seed in "${SEEDS[@]}"; do
  for arm in "${ARMS[@]}"; do pair "${arm}_s$seed" "$SEL2" "" arm "$arm" "$seed"; done
done
REPORT=$(q abr-report -D "$SEL2" $(me report))
GATEJOB=$(q abr-gate -D "$REPORT" $(me gate))
ANALYSIS=$(q analysis $(me analysis "$FIRST-$GATEJOB"))
MSG="ACT baseline redo (experiment 61) queued: suite $FIRST${AFTER:+ (after $AFTER)}, capture_v3 $CAPV3, rehearsal gate $GATE, sweep $SWEEP, select $SEL1, length $LENGTH, select $SEL2, arms $N_TRAIN trainings, $N_CELLS cell jobs (the last $LASTJOB), report $REPORT, gate $GATEJOB, analysis $ANALYSIS"
if [ $DRY = 1 ]; then echo "(dry run) $MSG"; else echo "[$(date '+%F %T')] $MSG" | tee -a "$LOG"; fi
echo "GATE_JOB=$GATEJOB"
