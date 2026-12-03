#!/usr/bin/env bash
# Experiment 62: How small can ACT's transformer be without losing accuracy? (2026-12-02, notes/act-small-transformer-20261202.md).
#
#   rehearsal  toy 20-step training (d256_ff1024_e2_novae) + 3-rollout cells + report check under rehearsal/
#   train      4 arms x 3 seeds (202, 101, 303), 40,000 steps each (12 trainings):
#              d256_ff1024_e4, d256_ff1024_e2, d128_ff512_e2, d256_ff1024_e2_novae
#   cells      all four Experiment 63 cells (servo, real_like_v1, real_like_offset_v1, bench_physics_v2), 100 placements
#   report     tools/act_ablation_report.py against Experiment 63's shared 52M baseline -> report.json, report.md
#   analysis   tools/queue_analysis.sh, last and without a dependency
#
#   simulation_code/queue_act_small_transformer_20261202.sh [--dry-run] [--front]
#   simulation_code/queue_act_small_transformer_20261202.sh --stage <rehearsal | train ARM SEED | cells ARM SEED | report | analysis IDS>
set -uo pipefail
ROOT=/home/win10ubuntu/projects/SO-ARM-101
PY=/home/win10ubuntu/miniforge3/envs/lerobot/bin/python
ENVV="env PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONPATH=$ROOT/src:/home/win10ubuntu/projects/lerobot-fork/src"
E=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/experiments
TREL=artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/act_small_transformer_20261202
TREAL=${QUEUE_ROOT_OVERRIDE:-$ROOT/$TREL}
T=$TREAL
BASE63=$E/act_baseline_redo_20261128
CAP=$E/offset_prevcmd_20261118/capture_v2
REL30=$ROOT/simulation_code/model/bench_pick_replace_v1_so101_servo_lift100_rel30/scene_bench_pick_replace_v1.xml
BUDGET=$E/retry_tranche_20261004/budget.json
SUITE=$BASE63/suite/probe_suite.path
LOG=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/QUEUE_LOG.txt
[ -n "${QUEUE_ROOT_OVERRIDE:-}" ] && LOG=$QUEUE_ROOT_OVERRIDE/QUEUE_LOG.txt
SELF=$ROOT/simulation_code/queue_act_small_transformer_20261202.sh
NOTE=notes/act-small-transformer-20261202.md
PREDICTIONS=notes/act-small-transformer-20261202-predictions.json
EXPERIMENT=62
TRANCHE=act-small-transformer-20261202
TRAINER="$ENVV $PY -u $ROOT/tools/vla_finetune.py --model act"
EVAL="$ENVV $PY -u $ROOT/tools/eval_policy.py --kind vla"
SEEDS=(202 101 303)
ARMS=(d256_ff1024_e4 d256_ff1024_e2 d128_ff512_e2 d256_ff1024_e2_novae)
CELLS=(servo servo_real_like_v1 servo_real_like_offset_v1 servo_bench_physics_v2)
STEPS=40000
REH=(); EVAL_LIMIT=()
MARK=$TREAL/rehearsal_passed

die() { echo "queue_act_small_transformer: $*" >&2; exit 1; }

arm_flags() {
  case ${1:?arm} in
    d256_ff1024_e4)       echo "--dim-model 256 --dim-feedforward 1024 --n-encoder-layers 4 --lr 1e-4 --backbone-lr 1e-5 --kl-weight 10" ;;
    d256_ff1024_e2)       echo "--dim-model 256 --dim-feedforward 1024 --n-encoder-layers 2 --lr 1e-4 --backbone-lr 1e-5 --kl-weight 10" ;;
    d128_ff512_e2)        echo "--dim-model 128 --dim-feedforward 512 --n-encoder-layers 2 --n-heads 4 --lr 1e-4 --backbone-lr 1e-5 --kl-weight 10" ;;
    d256_ff1024_e2_novae) echo "--dim-model 256 --dim-feedforward 1024 --n-encoder-layers 2 --no-vae --lr 1e-4 --backbone-lr 1e-5" ;;
    *) die "unknown arm '$1'" ;;
  esac
}

train() {
  local arm=${1:?arm} seed=${2:?seed} name out rc where attempt=1 attempts=${ST_ATTEMPTS:-4} flags
  name=${arm}_s$seed; out=$T/runs/$name
  [ -f "$out/result.json" ] && { echo "TRAIN $name: result.json exists, skipped"; return 0; }
  flags=$(arm_flags "$arm")
  mkdir -p "$out"
  local cmd=(env CUDA_LAUNCH_BLOCKING=${ST_CUDA_BLOCKING:-0} $TRAINER --scene "$REL30" --output-dir "$out" --data-dirs "$CAP"
             --seed "$seed" --run-name "ast-$name" --tranche "$TRANCHE" $ACT_ARGS --execs 30 --steps "$STEPS" $flags "${REH[@]}")
  echo "TRAIN $name: ${cmd[*]}"
  while :; do
    "${cmd[@]}" 2>&1 | tee -a "$out/train.log"; rc=${PIPESTATUS[0]}
    [ "$rc" = 0 ] && [ ! -f "$out/result.json" ] && rc=1
    [ "$rc" = 0 ] && { [ $attempt = 1 ] || echo "[$(date '+%F %T')] attempt $attempt exited 0: finished" | tee -a "$out/retry.log"; return 0; }
    where=$($PY -c "import json; print(json.load(open('$out/progress.json')).get('step', 0))" 2>/dev/null || echo unknown)
    if [ $attempt -ge $attempts ]; then
      echo "[$(date '+%F %T')] attempt $attempt exited $rc at step $where: FAILED, not retried again" | tee -a "$out/retry.log"; break
    fi
    echo "[$(date '+%F %T')] attempt $attempt exited $rc at step $where; retrying (attempt $((attempt + 1)) of $attempts) after 60 s." | tee -a "$out/retry.log"
    attempt=$((attempt + 1)); sleep 60
  done
  return "$rc"
}

cells() {
  local arm=${1:?arm} seed=${2:?seed} name ckpt cell physics out failed=0
  name=${arm}_s$seed; ckpt=$T/runs/$name/model/act.pt
  [ -f "$ckpt" ] || die "no checkpoint for $name ($ckpt)"
  [ -f "$SUITE" ] || die "no evaluation suite ($SUITE)"
  for cell in "${CELLS[@]}"; do
    out=$T/evals/${name}__$cell
    [ -f "$out/result.json" ] && { echo "CELL ${name}__$cell: result.json exists, skipped"; continue; }
    physics=none; case $cell in servo_*) physics=${cell#servo_} ;; esac
    mkdir -p "$out"
    $EVAL --checkpoint "$ckpt" --scene "$REL30" --suite "$SUITE" --physics "$physics" --execute 30 "${EVAL_LIMIT[@]}" --output-dir "$out" 2>&1 | tee -a "$out/eval.log"
    [ "${PIPESTATUS[0]}" = 0 ] && [ -f "$out/result.json" ] || { echo "CELL FAILED ${name}__$cell" >&2; failed=1; }
  done
  return $failed
}

stage() {
  local kind=${1:-}; shift || true
  case $kind in
    rehearsal)
      [ -f "$SUITE" ] || die "no evaluation suite ($SUITE)"
      rm -f "$MARK"; T=$TREAL/rehearsal; rm -rf "$T"; mkdir -p "$T"
      STEPS=20; TRANCHE=$TRANCHE-rehearsal
      REH=(--rehearsal --rollout-limit 1 --episode-limits 40 --batch 8 --micro 8 --eval-every 10 --scratch-every 10)
      EVAL_LIMIT=(--limit 3)
      train d256_ff1024_e2_novae 202 && cells d256_ff1024_e2_novae 202 || exit 1
      train d128_ff512_e2 202 && cells d128_ff512_e2 202 || exit 1
      $ENVV $PY -u "$ROOT/tools/act_ablation_report.py" --root "$T" --baseline-root "$T" --baseline-prefix d256_ff1024_e2_novae \
        --arms d256_ff1024_e2_novae d128_ff512_e2 --seeds 202 --rollouts 3 --title "Rehearsal: ACT small transformer" || exit 1
      date > "$MARK"; echo "rehearsal complete"; exit 0 ;;
    train)  train "$@"; exit $? ;;
    cells)  cells "$@"; exit $? ;;
    report)
      [ -f "$MARK" ] || { echo "The rehearsal did not pass: no report." >&2; exit 3; }
      $ENVV $PY -u "$ROOT/tools/act_ablation_report.py" --root "$T" --baseline-root "$BASE63" \
        --baseline-prefix lr1e-4_bb1e-5_kl10_steps40000 --arms "${ARMS[@]}" --allow-missing \
        --title "Experiment $EXPERIMENT: How small can ACT's transformer be?"
      exit $? ;;
    analysis)
      [ -f "$MARK" ] || { echo "The rehearsal did not pass: no analysis." >&2; exit 3; }
      exec bash "$ROOT/tools/queue_analysis.sh" --experiment $EXPERIMENT --note $NOTE --dir "$TREL" --predictions $PREDICTIONS --jobs "${1:-}" ;;
    *) echo "unknown stage '$kind'" >&2; exit 2 ;;
  esac
}

[ -f "$BUDGET" ] || die "missing $BUDGET"
ACT_ARGS=$($PY -c "import json; print(json.load(open('$BUDGET'))['act_ft_args'])") || die "cannot read act_ft_args"
if [ "${1:-}" = "--stage" ]; then shift; stage "$@"; fi

DRY=0; FRONT=0
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1; shift ;;
    --front)   FRONT=1; shift ;;
    *) die "unknown argument $1" ;;
  esac
done
for f in "$REL30" "$SUITE" "$CAP/train_manifest.path" "$ROOT/$NOTE" "$ROOT/$PREDICTIONS"; do
  [ -f "$f" ] || die "missing $f"
done

IDS=()
q() {
  local label=$1; shift
  local dep=()
  if [ "$1" = "-D" ]; then [ -n "$2" ] && dep=(-D "$2"); shift 2; fi
  if [ $DRY = 1 ]; then echo "tsp -L $label ${dep[*]} $*" >&2; echo 0; return; fi
  tsp -L "$label" "${dep[@]}" "$@"
}
[ $DRY = 1 ] || mkdir -p "$TREAL"
me() { echo bash "$SELF" --stage "$@"; }

REH_ID=$(q ast-rehearsal $(me rehearsal))
IDS+=("$REH_ID")
for arm in "${ARMS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    tr=$(q "ast-train-${arm}_s$seed" -D "$REH_ID" $(me train "$arm" "$seed"))
    cl=$(q "ast-cells-${arm}_s$seed" -D "$tr" $(me cells "$arm" "$seed"))
    IDS+=("$tr" "$cl")
  done
done
REP_ID=$(q ast-report -D "$REH_ID" $(me report))
IDS+=("$REP_ID")
ANA_ID=$(q analysis $(me analysis "${IDS[0]}-$REP_ID"))
IDS+=("$ANA_ID")

if [ $DRY = 0 ] && [ $FRONT = 1 ]; then
  for ((i=${#IDS[@]}-1; i>=0; i--)); do tsp -u "${IDS[$i]}"; done
fi
MSG="ACT small-transformer ablation (experiment $EXPERIMENT) queued$([ $FRONT = 1 ] && echo ' at the front'): rehearsal $REH_ID, ${#ARMS[@]} arms x ${#SEEDS[@]} seeds, report $REP_ID, analysis $ANA_ID"
if [ $DRY = 1 ]; then echo "(dry run) $MSG"; else echo "[$(date '+%F %T')] $MSG" | tee -a "$LOG"; fi
echo "QUEUED_JOBS=${IDS[0]}-$REP_ID"
echo "ANALYSIS_JOB=$ANA_ID"
