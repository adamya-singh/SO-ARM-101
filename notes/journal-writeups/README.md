# Experiment write-ups for the journal

One file per experiment, `NN.json`, where `NN` is the experiment's key in the Agentic Journal's record
(`python tools/journal_writeup.py record` lists them).
A planned experiment has a key from 9001 and no number; it keeps that key when it starts and is given its number.
The journal shows the file in that experiment's workspace,
in its **Write-up** tab. `56.json` is the model to copy: it is written as a post (see below). The older files
fill the fields under "Fields" and show as plain lists.

    python tools/journal_writeup.py check 41     # validate
    python tools/journal_writeup.py put 41       # validate, then upload

The reader is a new intern: plain words, short sentences, every term defined on first use. Write it in the order
the `experiment-analyze-explain` skill explains a result.

## Rules

- Every number comes from a file in this repo (a note, a report, a research-log entry). Never estimate, round
  differently from the source, or fill a gap from memory. If the source does not have it, leave it out.
- A table needs its baseline in it: mark the comparison rows `baseline` and the rows the experiment is about `ours`.
- `predictions` are only what was written down before the run (a predictions file, a pre-registered bar in the
  note). If nothing was registered, leave the list empty. Do not invent predictions after the fact.
- `trust` lists what makes the comparison fair (`ok: true`) and the limits (`ok: false`): one seed, sim only,
  different scenes, small n.
- Leave out any field you cannot fill from the sources. Every field is optional.
- No em dashes. No project shorthand without a definition.

## Fields

Without a post, what it asks and found:

| Field | Limit | What goes in it |
|---|---|---|
| `question` | 600 chars | What the experiment asks, in one or two sentences |
| `measure` | 600 | What is measured and how to read it |
| `outcome` | 600 | What came out, in one or two sentences |
| `setup` | 2500 | What a new intern must know first |
| `parts[]` | 8 parts | One per sub-question. `title` (200), `why` (800), `did` (800), `predictions[]` (`text` 300, `result`: `held`, `failed`, `half`, `open`), `table` (`head`: up to 8 cells; `rows[]`: up to 24, each `cells` as wide as `head` and `mark`: `baseline`, `ours` or `""`; a cell is at most 80 chars) or `null`, `conclusion` (800) |
| `trust[]` | 16 | `{text (400), ok}` |
| `meaning` | 1500 | What it means for the decision it informed |
| `lesson` | 600 | The one lesson |
| `next[]` | 6 | `{title (200), why (400)}`: follow-ups that were, or should be, run |
| `log` | 6000 | The research-log entry as markdown, only if one exists in `notes/research-log/` |

How the run went (`run`; with a post, only `state` and `line` are shown):

| Field | Limit | What goes in it |
|---|---|---|
| `state` | 120 | `Finished`, or `Running: <stage>` |
| `line` | 300 | When, how many stages, what is left |
| `watch[]` | 8 | `{title (80), note (160), href}`: `href` is an http(s) address (a W&B run) or `""` |
| `command` | 600 | A command that replays or re-runs it, only if the source gives one |
| `stages[]` | 24 | `{name (80), note (300), state}`: `done`, `trouble`, `running` or `waiting` |
| `housekeeping[]` | 16 | `{text (400), ok}`: committed, written up, logged |
| `files[]` | 24 | `{path (300), note (160)}`: the note, the report, the queue script, commits |

## The write-up as a post (`post`)

The journal shows a write-up in one tab, **Write-up**. When the file has a `post`, the tab is the status line
(`run.state`, `run.line`) and that post, and none of the fields above are shown. Write every new experiment this
way. `56.json` is the model, and `56_post.py` is how it was built.

The post follows the research-log shape of the `summarize-experiment-as-adamya` skill: the question as the title,
a TL;DR, then sections named Problem, Experiment, Predictions, Outcome, one "Why · ..." per mechanism,
Can I trust it?, Takeaway, What next, How it ran. Leave out a section that has nothing in it. The reader switches
experiments often, so every section opens as its gist and he zooms in only where he needs to.

| Field | Limit | What goes in it |
|---|---|---|
| `title` | 200 | The question, with the experiment's number: "56. Can ...?" |
| `tldr` | 500 | What we found and why it matters |
| `sections[]` | 12 | `name` (60), `gist` (320), `story[]` (8 blocks), `detail[]` (8 blocks, may be empty) |

- `gist` is one or two sentences and must stand alone: it is all that shows at first.
- `story` is the paragraph in Adamya's voice and the one chart it points at. Put the chart right after the
  paragraph. Keep numbers out of the sentences: they belong on the chart, in its caption or in a table.
- `detail` is for looking things up: exact settings, the full table, what a label means, the files.

A block is one of:

| `kind` | Fields |
|---|---|
| `text` | `text` (1200), markdown: bold, italic, code, links |
| `listing` | `text` (2400), fixed-width lines such as the queue's jobs, one per stage: name, result, note. The result words are coloured: `ok`, `failed` (it did not finish), `trouble` (it finished after something went wrong), `running`, `waiting` |
| `table` | `head` (up to 8 cells; empty strings for no heading), `rows` (up to 24, each as wide as `head`) |
| `figure` | `figure`, `caption` (500, markdown; start with the claim in bold) |
| `command` | `text` (600), shown with a copy button |
| `files` | `files[]`: `{path, note}` |
| `predictions` | `items[]`: `{text (300), result}`, only what was written down before the run |
| `checks` | `items[]`: `{text (400), ok}`: what makes the comparison fair (`true`) and its limits (`false`) |
| `next` | `items[]`: `{title (200), why (400)}`: follow-ups; the title becomes the new experiment's question |

A figure is one of (a `tone` is `accent`, `blue`, `soft`, `grey`, `good`, `bad` or `warn`; use `grey` for baselines):

| `type` | Fields |
|---|---|
| `bars` | A scoreboard. `of` (what the bars are out of), `rows[]`: `{label, value, note, tone, strong}` |
| `lines` | Curves. `x` (axis label), `log`, `series[]`: `{name, tone, dashed, thin, points: [[x, y], ...], end}` (`end` labels the last point), `marks[]`: `{y, label}` for a level line such as a bar set beforehand, `callouts[]`: `{x, y, label, tone}` |
| `outcomes` | One small bar per rollout. `column` (what a column is), `legend[]`: `{code, label, tone}` with one-character codes, `rows[]`: `{label, cells, total, gap}` where each cell is a string of codes, one per try |
| `columns` | One upright bar per case. `x`, `log`, `bars[]`: `{label, value, tone, top}` (`top` is the word above the bar), `marks[]` |

The numbers in a figure are never typed. Write a short script beside the write-up (`NN_post.py`) that reads the
run's result files and writes `post` into `NN.json`, then run `check`. The automatic analysis job
(`tools/queue_analysis.sh`) cannot run scripts here: it copies each number from a file it read, and what it writes
is marked not reviewed, so check its charts against the files.

## Charts beside the write-up

Any experiment can have live charts of the metrics its runs log, drawn by the journal itself from each run's
`metrics.jsonl` (the same numbers W&B has), with an "Open in W&B" button. They live in a second, small file,
`NN.charts.json`:

    {"experiment": "61",
     "results": "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/act_baseline_redo_20261128",
     "wandb": {"entity": "7adamyasingh-rutgers-university", "project": "so-arm101-v2-scaling", "group": "act"},
     "charts": [...]}

- `results`: the results folder, inside the repository. The runs are `<results>/runs/*/` when there is a `runs`
  folder, else every folder up to three levels down that holds `metrics.jsonl`, `heldout_curve.jsonl` or
  `train.log` (rehearsal folders are left out).
- `wandb`: the W&B entity and project (both required) and the group, the `family` the trainer gives
  `tracking.init_run` (`""` links the project page).
- `charts`: at most 8. Each has `key` (1 to 40 letters, digits, `-`, `_`; unique), `title` (80), `caption` (300:
  what the chart measures in plain words, which way is good, what to watch for in this experiment), `metrics` (1 to 8
  numbered W&B keys, one `*` allowed), `x` (normally `03_training/step`), `runs` (a glob on run names with `*` and
  `?`; `""` is every run; past 8 lines the rest are drawn thin and grey, so split a big sweep into one chart per
  question), `lineBy` (`run` or `metric`), `log`, `good` (`down`, `up` or `""`) and `marks` (up to 4 `{y, label}`
  levels, only ones read from a file or from `tracking.REFERENCES`).

An experiment with a launch file (`NN.launch.json`) already has charts. When both files exist, `journal_metrics.py`
takes the results folder and the default charts from the charts file.

    python3 tools/journal_metrics.py 61 --keys               # every key the runs logged, then the runs
    python3 tools/journal_metrics.py 61 --keys --rehearsal   # the same for the rehearsal's runs, before the real ones
    python tools/journal_writeup.py charts-check 61          # validate
    python tools/journal_writeup.py charts 61                # validate, then upload

Choose the charts from the `--keys` listing. At the end of the queue the analysis job has OpenClaw choose the final
charts from every key the runs logged and takes them with `journal_writeup.py charts NN --take`.

## Renumbered on Dec 7 2026

The Agentic Journal closed the gaps in its experiment numbers and gave every planned experiment a key
from 9001, since a planned experiment has no number until it starts (plan-keys-2026-12-07.json). The files here
were renamed to their new keys. Old number -> new number or key:

- 70 -> 64 (it ran: 64 is its number and its key)
- 64 -> key 9001 (not started, no number)
- 65 -> key 9002 (not started, no number)
- 66 -> key 9003 (not started, no number)
- 67 -> key 9004 (not started, no number)
- 68 -> key 9005 (not started, no number)
- 69 -> key 9006 (not started, no number)
- 71 -> key 9007 (not started, no number)
- 72 -> key 9008 (not started, no number)
- 73 -> key 9009 (not started, no number)
- 74 -> key 9010 (not started, no number)
- 75 -> key 9011 (not started, no number)
- 76 -> key 9012 (not started, no number)
- 77 -> key 9013 (not started, no number)
- 78 -> key 9014 (not started, no number)
- 79 -> key 9015 (not started, no number)
- 80 -> key 9016 (not started, no number)
- 81 -> key 9017 (not started, no number)

Notes, scripts and code comments written before Dec 7 2026 use the old numbers (70 is now 64; the others above are planned experiments, named by their keys now).
