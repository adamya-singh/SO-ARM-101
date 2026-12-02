# Agent instructions (Codex, Claude Code, any other agent)

This repository trains vision policies for the SO-ARM-101 bench task in a MuJoCo simulator and
runs them on the physical arm. The governing runbook is `notes/bench-pick-replace-v1.md`; the
running log is `notes/vision-rung-notebook.md`. A plain-English account of the placement work
(ladder, augmentation, closure analysis) for a newcomer is `notes/placement-generalisation-explained.md`.

## Skills

Skills live under `.claude/skills/<name>/SKILL.md`. They are plain Markdown procedures; an agent
that cannot load them as skills should read the file and follow it.

- `.claude/skills/experiment-analyze-explain/SKILL.md`: **experiment, analyze, explain.** Use it
  whenever an ML run underperforms its baseline, a result is surprising, or the user asks why a
  run behaved as it did or what to scale (data, model, steps). It prescribes the measurements
  (loss curves against a baseline, error decomposition along the task, train versus held-out on
  the same metric, capacity where the error concentrates, ambiguity in the data, pipeline
  parity), the decision rules, what to record, and how to explain the result to a new intern in
  plain technical English. Agents may invoke it on their own when a result would teach a new
  intern something; the user invokes it as `/experiment-analyze-explain`.

## Conventions that matter

- W&B panel order (user request 2026-09-10): log metrics under numbered section prefixes so the
  most important charts come first: `01_outcome/` (closed-loop success rates, safety frames,
  gate results), `02_generalisation/` (train vs held-out loss at chunk start 90 and the ratio),
  `03_training/` (loss), `04_throughput/` (steps/s, checkpoint age), `05_phases/` (gate flags).
  Sections sort alphabetically in the run workspace; keep the numbering on every new metric.
  The full standard (project, group/name/tags, step axes, summaries, fixed key names, reference
  lines, `wandb.json`, saved views) is `notes/wandb-standard.md`; new tools log through
  `src/so_arm101_v2/tracking.py`, which refuses unnumbered keys, and save a view with
  `tools/wandb_workspace.py --family <family>`.

- Placement policies (adopted 2026-09-12/13, evidence in the notebook): always train with random-shift
  augmentation (`random_shift=12`); 120k steps with the cosine schedule is the budget (more steps
  re-memorise); every run logs held-out loss during training (`on_checkpoint` observer,
  `02_generalisation/curve_*`); judge a recipe by held-out start-90 loss across seeds and rollouts
  pooled over seeds, never by one run's count of 30 (it swings by about 9); read the failed rollouts'
  pickup events before proposing the next lever; report closure error in millimetres against the
  working policy's jaw position (tolerance about 8 mm, working policy 1.7 mm) and read every loss in
  task units against the working policy's 2.5e-6 (2026-09-18: the policy is open-loop after the survey
  frame; the step-180 chunk corrects nothing because no training episode contains a correction).
- Frames sidecars: capture new suites with a frame row stride (`tools/capture_placements.py
  --frame-row-stride 30`), train with a `frame_stride` that is a multiple of it, and never delete a
  sidecar by hand (`tools/derive_strided_frames.py` then `tools/swap_strided_capture.py`, which
  byte-verifies first). The ladder's `train_manifest.path` points at its stride-18 copy since 2026-09-12.

- Python runs with `PYTHONNOUSERSITE=1` and `MUJOCO_GL=egl` from
  `/home/win10ubuntu/miniforge3/envs/lerobot/bin/python`; MuJoCo is pinned to 3.9.0.
- `artifacts/` is git-ignored; evidence files are force-added individually.
- Commit each tranche of work as it lands (code + tests + note).
- Never weaken the strict-grasp criterion, recalibrate the servos, or widen mechanical limits;
  shoulder lift never below -92 calibrated units.

## Experiments are designed on their merits (user rule, 2026-11-28)

An experiment's design answers one thing: what do we need to run to learn what we are trying to learn. Time, GPU
hours, VRAM, disk, the queue and "it has to fit overnight" are not part of that answer. Do not shorten training,
drop seeds, shrink the data, skip a baseline's tuning, reuse an old budget or cut the evaluation because of them.

- Design it first as if those limits did not exist: steps until the held-out curve says it is done, the seeds the
  claim needs, baselines tuned as carefully as the thing being tested, the same budget rule for every arm.
- Then say what it costs, and name every outside constraint that bites (how long it runs, what it blocks in the
  queue, what does not fit in memory). Bring both to the user with the plan, before queueing, so he can choose to
  adjust it. The choice is his; never make it silently.
- If he chooses a cheaper version, the note, the predictions file and the write-up say so in plain words: what
  the full design was, what was cut, and what that stops the result from showing.
- If a limit only shows up mid-run (a job is slower than planned, a queue is behind), stop and ask. Do not trim
  the experiment to make it fit.
- A budget carried over from an earlier experiment is a choice too. Say where it came from and whether the curve
  it was read from still applies.

## The experiment record (user request 2026-11-23)

The user reads every experiment in the Agentic Journal (`/experiments` on the laptop). The journal
is told about experiments from this repository; nothing reaches it by itself, so these steps are
part of the work, for every agent:

- **When an experiment is queued.** Create its record, so it shows as running:
  `python tools/journal_writeup.py add new.json`. The tool refuses a record that leaves a field out
  and says what each field is (status `planned` is for an experiment written down but not started,
  which needs no write-up yet). Then write a first
  `notes/journal-writeups/<NN>.json` with the question, the setup, the registered predictions
  (`result: "open"`) and `run.stages` as `waiting`, and `put` it. Update the stages when you check
  on the queue. Also write `notes/journal-writeups/<NN>.charts.json`: the results folder, the W&B entity,
  project and group (the trainer's `family`), and the charts that show how the run is going, chosen from the
  rehearsal's `python3 tools/journal_metrics.py <NN> --keys --rehearsal` listing, each caption saying what to
  watch for. Upload it with `python tools/journal_writeup.py charts <NN>`, so the journal shows the charts and
  an "Open in W&B" button from the first logged step. An experiment with a launch file already has charts and
  needs this only to change them. The fields are in `notes/journal-writeups/README.md`.
- **Every queue script ends with the analysis job** (user request 2026-11-25). A queue often finishes after
  the session that started it has gone, and then nobody reads the results. So the last job a queue script adds
  is `tsp -L analysis bash tools/queue_analysis.sh --experiment <NN> --note <note> --dir <results folder>
  [--predictions <file>] [--jobs <ids>]`, queued without `-d`/`-D` so it also runs after a failure. It copies
  the results folder's text files and the note to the laptop and has OpenClaw analyse them there. OpenClaw can
  read the whole project on this machine through `tools/pc_read.sh` (the code, every artifact, git history, the
  memory notes), in a sandbox with nothing writable, no GPU, no serial port and no network, so it cannot train,
  evaluate or move the arm. The job then appends OpenClaw's results section
  to the note, uploads the write-up (written as a post, the form the journal shows; the job's log says FAILED if
  the post is missing), sets the record's outcome and commits. OpenClaw also chooses the final charts
  (`charts.json`) from every metric the runs logged, and the job takes them into `<NN>.charts.json`. `--dry-run`
  shows what it would send. So the experiment needs its journal record and its note before the queue is built, and anything the
  analysis must know (the baselines, the question, the pass bars) has to be in the note or the predictions file.
  What OpenClaw writes is marked "not reviewed" in the note and the commit. If you are in a session when or
  after a queue ends, read `<results folder>/analysis_*.log`, check the numbers against the files and correct
  the note and the write-up; do not treat it as checked.
- **When it finishes and is analysed.** Complete the write-up and set the outcome, as Part 3 of the
  `experiment-analyze-explain` skill describes: `put <NN>`, then `update <NN>` with the status, the
  one-line answer and the numbers. An experiment is not done until its write-up is uploaded.
- **Rules for the write-up** are in `notes/journal-writeups/README.md`: every number from a file in
  this repository, baselines in the tables, only predictions that were written down before the run,
  plain words for a new intern.
- The journal's address is `JOURNAL_URL` (default: the laptop's tailnet address). If it does not
  answer, keep the JSON file, say so, and upload when it is back; do not skip the file.

### Prepared, not queued (2026-12-01)

An experiment can be made **ready** instead of queued: the user then sends it to the GPU queue from the journal (at
the end of the queue, or next) and watches its runs there. To make one ready:

1. Write `notes/journal-writeups/<NN>.launch.json`: `experiment`, `project`, `machine`, `script` (the queue script),
   `args`, `results` (the results folder), `wandb` {entity, project, group}, `charts` (at most 6 live charts: key,
   title, caption of at most 200 characters, metrics (one `*` allowed), x, runs, lineBy `run`|`metric`, log,
   good `down`|`up`|"", marks [{y, label}]), and optionally `rootEnv` (the script's own results-folder variable).
2. Rehearse it: `tools/queue_rehearse.sh <NN>` runs the script's dry run and then the script itself against a fake
   task spooler and a scratch folder, and writes `<results>/launch_rehearsal.json`. The GPU rehearsal stays a job in
   the real queue that a person runs; `--gpu-rehearsal-passed <marker>` adds the check that its marker exists.
3. Commit the launch file and the script (the PC refuses anything uncommitted or changed since the rehearsal), then
   `python tools/journal_writeup.py launch <NN>` gives the journal the plan; the record's status is `ready`.

What a queue script sent this way must provide (`simulation_code/queue_launch_selftest.sh` is the smallest example):
`--dry-run --json` prints one line `@@plan {"jobs", "gpu_hours", "stages": [{"name", "jobs", "hours"}], "results",
"wandb_group", "run_names"}` and queues nothing (`jobs` counts the jobs before the analysis job, and the stages add up
to it); a real call prints `QUEUED_JOBS=<first>-<last>` and `ANALYSIS_JOB=<id>` (optionally `QUEUED_COUNT=<n>` and
`JOB=<id>` per job as it goes); `--front` queues the same jobs and then runs `tsp -u` on each of its own ids, last to
first, so they run next in their order; `QUEUE_ROOT_OVERRIDE` (or the `rootEnv` variable) moves the results folder
and everything else the script writes, its QUEUE_LOG line included; jobs call `tsp` by name, every `-D` names a job
the script queued, no `-d`; runs live under `<results>/runs/<name>/` with `progress.json`; the analysis job (label
`analysis`) is queued last, without `-D`.

Sending is the user's decision. An agent may send a ready experiment only when the user asks for it in words: GET
`/api/experiments/launch?id=<NN>` for its `planSha`, then POST `/api/experiments/launch` with `{id, action: "send",
planSha, position: "end"|"next"}`. The journal runs `tools/journal_launch.sh send <NN> <launchId> <position>` over SSH,
which queues once and keeps a receipt (`<results>/launch_receipt.json`); the live charts come from
`tools/journal_metrics.py <NN>` (read-only, through `tools/pc_read.sh`), which reads each run's `metrics.jsonl`.
