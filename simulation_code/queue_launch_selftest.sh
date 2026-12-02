#!/usr/bin/env bash
# Self-test of the journal's launch path (tools/queue_rehearse.sh, tools/journal_launch.sh; 2026-12-01). It queues three jobs
# that do nothing and the analysis job, and only ever against the FAKE task spooler (tools/fake_tsp.py): it refuses to queue
# unless FAKE_TSP_DIR is set. It is the smallest script that provides what a queue script sent from the journal must provide
# (AGENTS.md, "Prepared, not queued"):
#
#   --dry-run --json   one stdout line `@@plan {"jobs", "gpu_hours", "stages", "results", "wandb_group", "run_names"}`; queues nothing
#   (no flag)          queues, then prints QUEUED_JOBS=<first>-<last> (the jobs before the analysis) and ANALYSIS_JOB=<id>
#   --front            the same, then `tsp -u` on each of its ids from the last to the first, so its jobs run next, in their order
#   QUEUE_ROOT_OVERRIDE  the results folder, and the queue log goes inside it (the rehearsal points it at a scratch folder)
#   the jobs call `tsp` by name, every -D names an id this script queued, and the analysis job is queued last, with no -D/-d
#
# Test hooks: SELFTEST_EXIT=<n> exits n before queueing anything; SELFTEST_FAIL_AFTER=<k> exits 3 after queueing k jobs;
# SELFTEST_SLEEP=<s> waits s seconds before queueing (a slow script, for the detached send).
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
EXPERIMENT=999
RESULTS_REL=artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/launch_selftest
T=${QUEUE_ROOT_OVERRIDE:-$ROOT/$RESULTS_REL}
if [ -n "${QUEUE_ROOT_OVERRIDE:-}" ]; then LOG=$T/QUEUE_LOG.txt; else LOG=$ROOT/artifacts/so_arm101_v2/bench_pick_replace_v1/QUEUE_LOG.txt; fi
RUNS=(toy_a toy_b toy_c)
HOURS_PER_RUN=0.01

die() { echo "queue_launch_selftest: $*" >&2; exit 1; }
DRY=0; JSON=0; FRONT=0
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1 ;;
    --json) JSON=1 ;;
    --front) FRONT=1 ;;
    *) die "unknown argument $1" ;;
  esac
  shift
done
[ $JSON = 1 ] && [ $DRY = 0 ] && die "--json goes with --dry-run"

if [ $DRY = 1 ]; then
  names=$(printf '"%s",' "${RUNS[@]}"); names=${names%,}
  hours=$(awk -v n=${#RUNS[@]} -v h=$HOURS_PER_RUN 'BEGIN { printf "%.2f", n * h }')
  plan="{\"jobs\":${#RUNS[@]},\"gpu_hours\":$hours,\"stages\":[{\"name\":\"toy trainings\",\"jobs\":${#RUNS[@]},\"hours\":$hours}],\"results\":\"$RESULTS_REL\",\"wandb_group\":\"launch-selftest\",\"run_names\":[$names]}"
  if [ $JSON = 1 ]; then echo "@@plan $plan"; else echo "(dry run) would queue ${#RUNS[@]} toy jobs and the analysis job: $plan"; fi
  exit 0
fi
[ -n "${FAKE_TSP_DIR:-}" ] || die "this self-test queues only against the fake task spooler (tools/fake_tsp.py, FAKE_TSP_DIR); it never touches the real queue"
[ -n "${SELFTEST_SLEEP:-}" ] && sleep "$SELFTEST_SLEEP"
[ -n "${SELFTEST_EXIT:-}" ] && { echo "self-test: exiting $SELFTEST_EXIT before queueing, as asked" >&2; exit "$SELFTEST_EXIT"; }

mkdir -p "$T/runs"
IDS=(); PREV=""
for name in "${RUNS[@]}"; do
  dep=(); [ -n "$PREV" ] && dep=(-D "$PREV")
  id=$(tsp -L "selftest-$name" "${dep[@]}" bash -c "mkdir -p '$T/runs/$name'") || die "tsp refused $name"
  echo "JOB=$id"
  IDS+=("$id"); PREV=$id
  if [ -n "${SELFTEST_FAIL_AFTER:-}" ] && [ ${#IDS[@]} -ge "$SELFTEST_FAIL_AFTER" ]; then
    echo "self-test: failing after ${#IDS[@]} queued jobs, as asked" >&2; exit 3
  fi
done
ANALYSIS=$(tsp -L analysis bash "$ROOT/tools/queue_analysis.sh" --experiment $EXPERIMENT --note notes/launch-selftest.md --dir "$T" --jobs "${IDS[0]}-${IDS[-1]}") \
  || die "tsp refused the analysis job"
echo "JOB=$ANALYSIS"
IDS+=("$ANALYSIS")
if [ $FRONT = 1 ]; then
  for ((i = ${#IDS[@]} - 1; i >= 0; i--)); do tsp -u "${IDS[$i]}" >/dev/null || die "tsp -u ${IDS[$i]} failed"; done
fi
mkdir -p "$(dirname "$LOG")"
echo "[$(date '+%F %T')] launch self-test (experiment $EXPERIMENT) queued: jobs ${IDS[0]}-$PREV, analysis $ANALYSIS$([ $FRONT = 1 ] && echo ', moved to the front')" >> "$LOG"
echo "QUEUED_JOBS=${IDS[0]}-$PREV"
echo "ANALYSIS_JOB=$ANALYSIS"
