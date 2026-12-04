#!/usr/bin/env bash
# The last job of every experiment queue: when the queue's jobs are over, have OpenClaw analyse the results, then
# put its analysis into the note, upload the journal write-up and commit. Without it a queue that finishes after
# its session has ended is read by nobody (2026-11-22: RL on SmolVLA, experiments 51 and 52).
#
# Queue it LAST and without -d / -D, so it also runs when an earlier job failed (a failure needs reading too):
#
#   tsp -L analysis bash tools/queue_analysis.sh --experiment 58 \
#       --note notes/my-experiment-20261201.md \
#       --dir artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/my_experiment_20261201 \
#       --predictions notes/my-experiment-20261201-predictions.json --jobs 300-342
#
#   --experiment  the experiment's number in the journal (python tools/journal_writeup.py record); required
#   --note        the experiment's note, where the results section goes; required
#   --dir         the folder the jobs wrote their results to; required
#   --predictions the file of predictions registered before the run, if there is one
#   --jobs        the task-spooler ids of the queue's jobs, as text for the reader ("300-342")
#   --dry-run     print what would be sent and the instructions, start nothing
#   --smoke       send OpenClaw a harmless file task instead of an analysis (tests the whole round trip)
#
# How it works (user request 2026-11-25: OpenClaw does the analysis, and it can read this whole project on the PC
# but not write to it). OpenClaw runs on the laptop. It reads this machine through tools/pc_read.sh, a sandbox
# with nothing writable, no GPU, no serial port and no network, so it cannot train, evaluate or move the arm:
#   1. The results folder's text files (reports, matrices, logs; no models, frames or telemetry), the note, the
#      predictions, `tsp -l`, and the rules (the skill, the write-up guide, its model and a voice example) are copied to the laptop,
#      into ~/.openclaw/workspace/so-arm-101-analysis/exp-<NN>/in, with a helper, in/pcread, that runs one
#      read-only command on this machine (the code, every artifact, git history, the memory notes).
#      Also in/metrics-keys.txt (every metric the runs logged: tools/journal_metrics.py <NN> --keys) and
#      in/charts-now.json (the experiment's charts file, or its launch file's charts, when it has one).
#   2. `openclaw agent` is given the instructions and writes four files into .../out: results.md (the results
#      section for the note), <NN>.json (the journal write-up), patch.json (the record's outcome) and charts.json
#      (the charts of the logged metrics the journal keeps beside the write-up).
#   3. This machine copies them back, appends results.md to the note (it never rewrites the note), validates and
#      uploads the write-up, sets the outcome, takes the charts (tools/journal_writeup.py charts <NN> --take: it writes
#      notes/journal-writeups/<NN>.charts.json and uploads it; a failure there is only a NOTE in the log) and commits
#      the note, the write-up and the charts file. Nothing is pushed.
# The job returns at once; steps 2 and 3 run detached, so the GPU queue is never held. The log is
# <dir>/analysis_<time>.log. ANALYSIS_HOST (default ubuntu-laptop), ANALYSIS_TIMEOUT in seconds (default 3000),
# ANALYSIS_MODEL (an OpenClaw model id) and ANALYSIS_THINKING (default high). The model is Gemini 4 Argon until
# Neon is available to us (user, 2026-11-25); change MODEL below then. OpenClaw's own default is a fast model.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
experiment="" note="" dir="" predictions="" jobs="" dry=0 smoke=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --experiment) experiment="$2"; shift 2 ;;
    --note) note="$2"; shift 2 ;;
    --dir) dir="$2"; shift 2 ;;
    --predictions) predictions="$2"; shift 2 ;;
    --jobs) jobs="$2"; shift 2 ;;
    --dry-run) dry=1; shift ;;
    --smoke) smoke=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
if [[ -z "$experiment" || -z "$note" || -z "$dir" ]]; then
  echo "Usage: tools/queue_analysis.sh --experiment NN --note notes/X.md --dir <results folder> [--predictions FILE] [--jobs IDS] [--dry-run|--smoke]" >&2
  exit 2
fi
cd "$ROOT"
[[ "$experiment" =~ ^[0-9]{2,3}$ ]] || { echo "--experiment is the journal's number, like 58" >&2; exit 2; }
[[ -d "$dir" ]] || { echo "No results folder $dir" >&2; exit 2; }
[[ -f "$note" ]] || { echo "No note $note" >&2; exit 2; }
[[ -z "$predictions" || -f "$predictions" ]] || { echo "No predictions file $predictions" >&2; exit 2; }

HOST="${ANALYSIS_HOST:-ubuntu-laptop}"
TIMEOUT="${ANALYSIS_TIMEOUT:-3000}"
MODEL="${ANALYSIS_MODEL:-google-vertex/gemini-4-argon}"
REMOTE=".openclaw/workspace/so-arm-101-analysis/exp-$experiment"   # under the laptop user's home
stamp="$(date +%Y%m%dT%H%M%S)"
log="$dir/analysis_$stamp.log"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST")

# ---- What OpenClaw is given.
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/in/results" "$stage/in/rules" "$stage/out"
( cd "$dir" && find . -type f \( -name '*.json' -o -name '*.txt' -o -name '*.md' -o -name '*.jsonl' -o -name '*.csv' -o -name '*.log' \) \
    -size -2M -not -path '*/telemetry/*' -not -path '*/wandb/*' -not -path '*/model/*' -not -path '*/frames/*' \
    -not -name 'analysis_*.log' -print0 | rsync -a --from0 --files-from=- . "$stage/in/results/" )
cp "$note" "$stage/in/note.md"
[[ -n "$predictions" ]] && cp "$predictions" "$stage/in/predictions.json"
(tsp -l 2>/dev/null || echo "tsp -l could not be read") > "$stage/in/tsp.txt"
cp .claude/skills/experiment-analyze-explain/SKILL.md "$stage/in/rules/analysis-skill.md"
cp notes/journal-writeups/README.md "$stage/in/rules/writeup-guide.md"
cp notes/journal-writeups/56.json "$stage/in/rules/writeup-model-56.json"
cp ~/.claude/skills/summarize-experiment-as-adamya/references/example-entry.md "$stage/in/rules/voice-example.md" 2>/dev/null || true
python3 tools/journal_writeup.py record > "$stage/in/journal-record.txt" 2>/dev/null || echo "the journal did not answer" > "$stage/in/journal-record.txt"
# Every metric the runs logged, for choosing the charts; never a reason to stop.
charts_file="notes/journal-writeups/$experiment.charts.json"; launch_file="notes/journal-writeups/$experiment.launch.json"
if [[ -f "$charts_file" || -f "$launch_file" ]]; then keys_from=(); else keys_from=(--results "$dir"); fi
python3 tools/journal_metrics.py "$experiment" --keys ${keys_from[@]+"${keys_from[@]}"} > "$stage/in/metrics-keys.txt" 2>&1 \
  || echo "(tools/journal_metrics.py $experiment --keys failed, so this list is incomplete or empty; read the runs' metrics.jsonl through in/pcread)" >> "$stage/in/metrics-keys.txt"
if [[ -f "$charts_file" ]]; then
  cp "$charts_file" "$stage/in/charts-now.json" || true
elif [[ -f "$launch_file" ]]; then
  python3 -c 'import json, sys; print(json.dumps({"charts": json.load(open(sys.argv[1])).get("charts", [])}, indent=1))' "$launch_file" \
    > "$stage/in/charts-now.json" 2>/dev/null || rm -f "$stage/in/charts-now.json"
fi
cat > "$stage/in/pcread" <<PCREAD
#!/usr/bin/env bash
# Run one read-only shell command in the SO-ARM-101 repository on the PC. Usage: ./pcread '<command line>'
# Nothing there can be changed through this; see tools/pc_read.sh in the repository for what it can see.
exec ssh -o BatchMode=yes -o ConnectTimeout=15 ${ANALYSIS_PC_HOST:-win10ubuntu} "$ROOT/tools/pc_read.sh \$(printf '%q' "\$*")"
PCREAD
chmod +x "$stage/in/pcread"
size="$(du -sh "$stage/in" | cut -f1)"; count="$(find "$stage/in" -type f | wc -l)"

base="\$HOME/$REMOTE"
# Optional lines of the instructions, built here: a \${x:+...} with an apostrophe inside a here-document breaks bash.
pred_line=""; [[ -n "$predictions" ]] && pred_line=$'\n- in/predictions.json: the predictions registered before the run.'
jobs_line=""; [[ -n "$jobs" ]] && jobs_line=" The jobs of this experiment were $jobs."
if [[ $smoke -eq 1 ]]; then
  cat > "$stage/prompt.txt" <<PROMPT
This is a test of an automatic job, not real work. In the folder $base there is a folder "in". Do exactly this and nothing else: (1) count the files under $base/in/results; (2) run \`$base/in/pcread 'git log --oneline -1; ls tools | wc -l'\` and note its two lines; (3) run \`$base/in/pcread 'echo x > notes/zz_test.txt; echo rc=\$?'\` and note what it printed (it should be refused). Write a file $base/out/results.md with those three findings, one per line. Do not touch anything outside $base. Reply with one line saying you wrote it.
PROMPT
else
  cat > "$stage/prompt.txt" <<PROMPT
This is an automatic job with nobody watching, so do not ask questions: decide, do the work, and write down what you decided.

A machine-learning experiment queue has finished for the SO-ARM-101 robot-arm project (experiment $experiment in the Agentic Journal's record). Everything you need is in $base/in on this computer:
- in/results/: the report, matrix, summary, result and log files the jobs wrote.
- in/metrics-keys.txt: every metric the runs logged (the same numbers W&B has), with how many runs logged each and its first and last value. The full curves are in each run folder's metrics.jsonl, heldout_curve.jsonl and train.log under in/results (files over 2 MB are not copied; read those through in/pcread).
- in/charts-now.json (if it is there): the charts the journal showed while it ran.
- in/note.md: the experiment's note (its plan, what was run, the baselines).$pred_line
- in/tsp.txt: the job queue's listing. A job with a non-zero exit failed; "skipped" jobs did not run.$jobs_line
- in/journal-record.txt: the journal's experiments, so you can name the ones this builds on.
- in/pcread: reads the rest of the project on the PC where it lives. \`$base/in/pcread '<shell command>'\` runs the command in the repository's root there, read-only: the code (tools/, src/), every file under artifacts/ (in/results is only a copy of this experiment's small text files), notes/, the git history (git log, git show) and the project's memory notes (~/.claude/projects/-home-win10ubuntu-projects-SO-ARM-101/memory on the PC). Use grep, cat, head, sed -n, find, wc, git and python3 for reading. Nothing can be written, started or sent from there, and it has no GPU, so do not try to run tools, training or evaluation through it. Use it whenever the answer depends on how a number was computed (read the code that wrote it), on a baseline from another experiment, or on a file the copy does not have.
- in/rules/analysis-skill.md: how to analyse and explain a result. Follow it on the files you have; you cannot take new measurements, so if one is needed, say which under the follow-ups.
- in/rules/writeup-guide.md and in/rules/writeup-model-56.json: the fields, limits and rules of a journal write-up, and a finished one to copy. The journal shows a write-up as its "post": read the guide's section on the post and the post inside the model before you write anything.
- in/rules/voice-example.md (if it is there): a research-log entry the user approved. The post's paragraphs are in this voice.

Write exactly these four files into $base/out:
1. results.md: the results section for the note, starting with a "## Results" heading that carries today's date. Tables with their baseline rows, what held and what failed, what it means for the decision the experiment was for, the limits, and what to run next.
2. $experiment.json: the journal write-up, following the guide exactly (valid JSON, only the guide's fields, within its limits). It MUST have a "post": that is all the journal shows, with run.state and run.line as its status line. The post is the research-log entry with its charts: the question as its title, a TL;DR, then the sections the guide names, in its order. Every section opens with a gist of one or two sentences that makes sense alone, then a story (a short paragraph in the first person, in the user's voice as in the model and the voice example, with one chart or table right after the paragraph that points at it), then the details (exact settings, the full table, the files). Keep numbers out of the sentences: they go on the charts, in captions, in tables and in the listing of stages. A chart's numbers are copied from a file you read, as that file gives them; draw no chart you would have to estimate. Also fill the guide's other fields (question, measure, outcome, parts with their tables and predictions, trust, next, run) as before: they are the record the post is checked against.
3. patch.json: {"status": "worked" | "failed" | "mixed" | "finding", "answer": "<one line>", "numbers": ["<up to 8 short strings>"]}. If the queue failed part-way, write up what exists, name the failed stage as "trouble" in run.stages, and use "status": "running".
4. charts.json: {"charts": [...]}: the up to 8 charts of the logged metrics that the journal keeps beside the write-up, drawn by the journal itself from the runs' files. The journal draws the experiment's baseline on every chart by itself when its charts file names one; a chart whose baseline is one of its marks (a throughput or memory level) says "baseline": "none", and a chart may say "baseline": [metric keys] when the baseline's line is the mean of other keys (a loss the baseline logs in parts); otherwise leave "baseline" out. Go through ALL the keys in in/metrics-keys.txt and choose the ones a reader needs to judge this experiment: first what shows the outcome and whether the policy generalises (held-out against training), then what shows whether training was healthy (loss, gradient size), then anything that explains a failure or a surprise in this run; leave out throughput unless it explains something. Each chart: key (letters, digits, - and _), title, caption (at most 300 characters: what the chart measures in plain words, which way is good, and what it showed in THIS run), metrics (1 to 8 exact keys from the listing, or one with a single *), x (the step key, normally 03_training/step), runs (a glob on run names, "" for every run; use it to keep a chart readable when there are many runs), lineBy ("run" or "metric"), log (true or false), good ("down", "up" or ""), marks (up to 4 of {y, label} for a level the curve should be read against; only levels you read from a file). If the runs logged no metrics, write {"charts": []}.

Rules: every number comes from a file you read; copy it as the file gives it and never estimate one. If predictions were registered, mark every one of them held, failed, half or open, not only the headline ones, and say plainly which failed. Plain words for a new intern, every term defined on first use, no em dashes. Write only inside $base. Reach the PC only through in/pcread, never with ssh directly, and do not contact any other computer or start jobs. If a claim rests on how a probe, a score or a gain is computed, read that code through in/pcread and say what you found; do not guess. Finish by replying with five short lines: what the experiment found, what failed, what you could not determine, which files you wrote, and anything a person should check.
PROMPT
fi

if [[ $dry -eq 1 ]]; then
  echo "Would send $count files ($size) to $HOST:~/$REMOTE/in, run OpenClaw for up to ${TIMEOUT}s, and log to $log."
  echo "Files: $(cd "$stage/in" && find . -type f | sort | head -12 | tr '\n' ' ')..."
  echo; cat "$stage/prompt.txt"
  exit 0
fi

# ---- Failures a person must see are this job's exit code in `tsp -l`.
if ! "${SSH[@]}" 'command -v openclaw >/dev/null && systemctl --user is-active --quiet openclaw-gateway.service' 2>/dev/null; then
  echo "OpenClaw could not be reached on $HOST (no ssh, no openclaw command, or its gateway is stopped), so experiment $experiment was NOT analysed. Run this job again when it is back." >&2
  exit 4
fi
"${SSH[@]}" "rm -rf ~/$REMOTE && mkdir -p ~/$REMOTE/out"
rsync -a -e "ssh -o BatchMode=yes" "$stage/in" "$stage/prompt.txt" "$HOST:$REMOTE/"

# ---- The rest runs detached: OpenClaw's turn, then bringing its files home.
finish="$dir/.analysis_finish_$stamp.sh"
cat > "$finish" <<FINISH
#!/usr/bin/env bash
set -uo pipefail
cd "$ROOT"
say() { echo "[\$(date +%H:%M:%S)] \$*"; }
say "OpenClaw ($MODEL) is analysing experiment $experiment on $HOST (up to ${TIMEOUT}s)."
ssh -o BatchMode=yes -o ServerAliveInterval=30 "$HOST" 'openclaw agent --agent main --session-key so-arm-101-exp-$experiment-analysis-$stamp --message-file ~/$REMOTE/prompt.txt --timeout $TIMEOUT --thinking ${ANALYSIS_THINKING:-high} --model $MODEL' 2>&1 | tail -60
out="\$(mktemp -d)"
rsync -a -e "ssh -o BatchMode=yes" "$HOST:$REMOTE/out/" "\$out/" || { say "FAILED: could not copy OpenClaw's files back."; exit 1; }
say "OpenClaw wrote: \$(ls "\$out" | tr '\n' ' ')"
if [[ $smoke -eq 1 ]]; then
  say "Smoke test. results.md says:"; cat "\$out/results.md" 2>/dev/null || say "FAILED: no results.md"
  rm -rf "\$out" "$finish"; exit 0
fi
ok=1
if [[ -s "\$out/results.md" ]]; then
  { echo; echo "<!-- written by OpenClaw from the queue's files, $stamp; not reviewed -->"; cat "\$out/results.md"; } >> "$note"
  say "Appended the results section to $note."
else say "FAILED: no results.md, the note is unchanged."; ok=0; fi
if [[ -s "\$out/$experiment.json" ]]; then
  cp "\$out/$experiment.json" "notes/journal-writeups/$experiment.json"
  python3 -c "import json,sys; sys.exit(0 if (json.load(open('notes/journal-writeups/$experiment.json')).get('post') or {}).get('sections') else 1)" || { say "FAILED: the write-up has no post, so the journal will show it as plain lists. Write the post (notes/journal-writeups/README.md)."; ok=0; }
  if python3 tools/journal_writeup.py put $experiment; then
    [[ -s "\$out/patch.json" ]] && { python3 tools/journal_writeup.py update $experiment "\$out/patch.json" || { say "FAILED: the record's outcome was refused."; ok=0; }; }
  else say "FAILED: the write-up is not valid or the journal refused it. The file is kept at notes/journal-writeups/$experiment.json."; ok=0; fi
else say "FAILED: no write-up file."; ok=0; fi
# The charts are secondary: a failure here is a NOTE and never stops the steps above or the commit.
if [[ -s "\$out/charts.json" ]]; then
  python3 tools/journal_writeup.py charts $experiment --take "\$out/charts.json" --results "$dir" \
    || say "NOTE: the charts OpenClaw chose (charts.json) were not taken or not uploaded; see the lines above. The write-up is not affected."
fi
paths=("$note" "notes/journal-writeups/$experiment.json")
[[ -f "notes/journal-writeups/$experiment.charts.json" ]] && paths+=("notes/journal-writeups/$experiment.charts.json")
git add -- "\${paths[@]}" 2>/dev/null
git commit -q -m "Experiment $experiment: results section and journal write-up, written by OpenClaw at the end of the queue (not reviewed)" -- "\${paths[@]}" && say "Committed \$(git log --oneline -1 | cut -c1-70)"
[[ \$ok -eq 1 ]] && say "Done." || say "Done, with the failures above."
rm -rf "\$out" "$finish"
FINISH
{ echo "queue_analysis: experiment $experiment, started $(date -Is), $count files ($size) sent to $HOST:~/$REMOTE"; echo "note: $note"; echo "results: $dir"; echo; } > "$log"
setsid nohup bash "$finish" >> "$log" 2>&1 < /dev/null &
echo "Experiment $experiment was handed to OpenClaw on $HOST (pid $!). Its log: $log"
