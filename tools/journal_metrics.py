#!/usr/bin/env python3
"""The live charts of a running experiment, for the Agentic Journal (2026-12-01). Read-only.

The journal runs it through tools/pc_read.sh (a sandbox with nothing writable and no network):

  echo '{"metrics": ["02_generalisation/heldout_start_90", "03_training/loss"], "x": "03_training/step", "maxPoints": 300}' \\
    | python3 tools/journal_metrics.py NN

An empty stdin means: the metrics named by the charts of notes/journal-writeups/<NN>.charts.json, or, when there is no
readable charts file, of <NN>.launch.json; the results folder comes from the same file. A metric may contain one `*`
("02_generalisation/pose/*"). It reads the runs (below) and prints ONE line, `@@metrics {json}`:

  {"ok": true, "experiment": "75", "runs": [{"name", "state": "waiting|running|finished|failed", "step", "steps",
   "wandbUrl", "updatedAt"}], "series": [{"run", "metric", "points": [[x, y], ...]}], "readAt": <epoch s>}
  {"ok": false, "error": "..."}

Where the numbers come from, per run and metric: <run>/metrics.jsonl (every scalar the trainer logged, written by
so_arm101_v2.tracking since 2026-12-01); for runs without it, heldout_curve.jsonl (-> 02_generalisation/<key>, e.g.
heldout_start_90, and per_pose -> 02_generalisation/pose/<pose>) and the trainers' `VLA step N/M loss L grad G R samples/s
wait W% eta E h` lines in train.log (tools/vla_finetune.py: ACT and SmolVLA; tools/pi05_finetune.py prints the same line
starting `PI05 step`, its loss is 03_training/flow_loss) (-> 03_training/loss, 03_training/grad_norm,
04_throughput/samples_per_s, 04_throughput/data_wait_fraction, 04_throughput/eta_hours). When the step goes back (a retry
from an earlier checkpoint), the points after it are dropped. Each series is cut to maxPoints (120 when there are more than
12 runs) by bucket means. Run names the rehearsed plan lists (launch_rehearsal.json) that have no folder yet are listed as
waiting. The state is from progress.json (status, step, steps_target, wandb_url) and result.json; wandb.json supplies the
W&B address too.

The runs: <results>/runs/*/ when <results>/runs is a folder (the queue scripts sent from the journal, 61, 71, 72). Otherwise
every folder up to 3 levels under <results> that holds metrics.jsonl, heldout_curve.jsonl or train.log, or a progress.json
of a training run (one with a step, a W&B run, or a step target while it is not complete: a capture or a statistics job
writes progress.json too, e.g. 62's cap2400_s30/ and stats/). Folders whose name starts with `rehearsal`, and evaluations,
evals, cells, model, wandb, frames, telemetry and suite, are never entered. A run is named by its folder, or by its path
under <results> when two runs share a folder name.

  python3 tools/journal_metrics.py NN --keys [--rehearsal] [--results DIR]

prints, as plain text for a person or an agent, every metric key the runs logged (how many runs, how many points, the
step range, the first and last value in one run), then the runs with their state, step and W&B address. --rehearsal
reads the rehearsal's runs instead (the folders under <results>/rehearsal*/), so charts can be chosen before the real
runs start. --results reads that folder (inside the repository) without a charts or launch file (tools/queue_analysis.sh).
"""
from __future__ import annotations

import json
import math
from collections import Counter
import os
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(os.environ.get("JOURNAL_LAUNCH_ROOT") or Path(__file__).resolve().parent.parent)
NN = re.compile(r"^[0-9]{2,3}$")
DEFAULT_X = "03_training/step"
TRAIN_LINE = re.compile(r"^(VLA|PI05) step (\d+)/(\d+) loss (\S+) grad (\S+) (\S+) samples/s wait (\d+)% eta (\S+) h", re.M)
LOSS_KEY = {"VLA": "03_training/loss", "PI05": "03_training/flow_loss"}   # the key each trainer logs its loss under
RUN_FILES = ("metrics.jsonl", "heldout_curve.jsonl", "train.log")
NOT_RUNS = {"evaluations", "evals", "cells", "model", "wandb", "frames", "telemetry", "suite"}
DEPTH = 3


class Pattern:
    def __init__(self, text: str):
        if not isinstance(text, str) or not text or text.count("*") > 1:
            raise ValueError(f"a metric is a key with at most one '*', got {text!r}")
        self.text = text
        self.prefix, _, self.suffix = text.partition("*")
        self.wild = "*" in text
        self.needle = max(self.prefix, self.suffix, key=len)   # a substring every matching line contains

    def match(self, key: str) -> bool:
        if not self.wild:
            return key == self.text
        return len(key) >= len(self.prefix) + len(self.suffix) and key.startswith(self.prefix) and key.endswith(self.suffix)


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


class Series:
    """metric -> {x: y} for one run and one source; a step that goes back drops the points from there on."""

    def __init__(self):
        self.data: dict[str, dict] = {}
        self.last_x = None

    def add(self, x, values: dict):
        if self.last_x is not None and x < self.last_x:
            for points in self.data.values():
                for old in [k for k in points if k >= x]:
                    del points[old]
        self.last_x = x
        for key, y in values.items():
            self.data.setdefault(key, {})[x] = y


def read_lines(path: Path) -> list[str]:
    try:
        return path.read_text(errors="replace").splitlines()
    except OSError:
        return []


def from_metrics_jsonl(path: Path, patterns: list[Pattern], x_key: str) -> Series:
    out = Series()
    needles = [p.needle for p in patterns]
    for line in read_lines(path):
        if not any(n in line for n in needles):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:   # a line being written
            continue
        if not isinstance(row, dict):
            continue
        x = number(row.get(x_key, row.get("step")))
        if x is None:
            continue
        values = {k: y for k, v in row.items() if k != "step" and any(p.match(k) for p in patterns) and (y := number(v)) is not None}
        if values:
            out.add(x, values)
    return out


def from_fallbacks(run: Path, patterns: list[Pattern]) -> Series:
    out = Series()
    for line in read_lines(run / "heldout_curve.jsonl"):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        x = number(row.get("step")) if isinstance(row, dict) else None
        if x is None:
            continue
        values = {f"02_generalisation/{k}": y for k, v in row.items() if k != "step" and (y := number(v)) is not None}
        if isinstance(row.get("per_pose"), dict):   # logged as 02_generalisation/pose/<pose> by the trainer
            values.update({f"02_generalisation/pose/{k}": y for k, v in row["per_pose"].items() if (y := number(v)) is not None})
        values = {k: v for k, v in values.items() if any(p.match(k) for p in patterns)}
        if values:
            out.add(x, values)
    curve = out
    log = Series()
    try:
        text = (run / "train.log").read_text(errors="replace") if (run / "train.log").exists() else ""
    except OSError:
        text = ""
    for m in TRAIN_LINE.finditer(text):
        try:
            values = {LOSS_KEY[m.group(1)]: float(m.group(4)), "03_training/grad_norm": float(m.group(5)),
                      "04_throughput/samples_per_s": float(m.group(6)), "04_throughput/data_wait_fraction": int(m.group(7)) / 100,
                      "04_throughput/eta_hours": float(m.group(8))}
        except ValueError:
            continue
        values = {k: v for k, v in values.items() if math.isfinite(v) and any(p.match(k) for p in patterns)}
        if values:
            log.add(int(m.group(2)), values)
    for key, points in log.data.items():
        curve.data.setdefault(key, {}).update(points)
    return curve


def downsample(points: list, most: int) -> list:
    if len(points) <= most:
        return points
    out, size = [], len(points) / most
    for b in range(most):
        chunk = points[int(b * size):int((b + 1) * size)] or [points[min(int(b * size), len(points) - 1)]]
        xs, ys = [p[0] for p in chunk], [p[1] for p in chunk]
        x = sum(xs) / len(xs)
        out.append([round(x) if all(isinstance(v, int) for v in xs) else x, sum(ys) / len(ys)])
    return out


def compact(y):
    return float(f"{y:.6g}") if isinstance(y, float) else y


def read_json(path: Path):
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def run_state(run: Path, latest_step, name: str | None = None):
    progress = read_json(run / "progress.json") or {}
    wandb = read_json(run / "wandb.json") or {}
    status = str(progress.get("status", ""))
    if (run / "result.json").exists() or status == "complete":
        state = "finished"
    elif status == "failed":
        state = "failed"
    elif progress or (run / "train.log").exists() or (run / "metrics.jsonl").exists():
        state = "running"
    else:
        state = "waiting"
    times = [progress.get("updated_at")] + [p.stat().st_mtime for p in (run / "metrics.jsonl", run / "train.log", run / "progress.json") if p.exists()]
    times = [t for t in times if isinstance(t, (int, float))]
    step = progress.get("step", latest_step)
    return dict(name=name or run.name, state=state, step=step if isinstance(step, (int, float)) else latest_step,
                steps=progress.get("steps_target"), wandbUrl=progress.get("wandb_url") or wandb.get("url"),
                updatedAt=round(max(times)) if times else None)


def experiment_file(nn: str) -> tuple[str, dict]:
    """(which file, its content): notes/journal-writeups/<NN>.charts.json when it is readable, else <NN>.launch.json."""
    tried = []
    for kind in ("charts", "launch"):
        rel = f"notes/journal-writeups/{nn}.{kind}.json"
        spec = read_json(ROOT / rel)
        if spec is not None:
            return kind, spec
        tried.append(f"no readable {kind} file ({rel})")
    raise ValueError(f"experiment {nn} has " + " and ".join(tried))


def results_of(kind: str, spec: dict) -> str:
    results = spec.get("results")
    if not isinstance(results, str) or not results or results.startswith("/") or ".." in Path(results).parts:
        raise ValueError(f"the {kind} file has no results folder inside the repository")
    return results


def is_run(folder: Path) -> bool:
    if any((folder / name).is_file() for name in RUN_FILES):
        return True
    progress = read_json(folder / "progress.json")
    if progress is None:
        return False
    return any(k in progress for k in ("step", "wandb_id", "wandb_url", "final")) or \
        ("steps_target" in progress and progress.get("status") != "complete")


def find_runs(base: Path) -> list[Path]:
    """The run folders of a results folder (the module's docstring says which)."""
    if (base / "runs").is_dir():
        return sorted((p for p in (base / "runs").iterdir() if p.is_dir()), key=lambda p: p.name)
    found = []

    def walk(folder: Path, depth: int):
        try:
            entries = sorted(os.scandir(folder), key=lambda e: e.name)
        except OSError:
            return
        for entry in entries:
            if entry.name.startswith("rehearsal") or entry.name in NOT_RUNS or not entry.is_dir(follow_symlinks=False):
                continue
            path = Path(entry.path)
            if is_run(path):
                found.append(path)
            elif depth < DEPTH:
                walk(path, depth + 1)

    walk(base, 1)
    return found


def rehearsal_runs(base: Path) -> list[Path]:
    """The runs of the rehearsal: found the same way inside each <results>/rehearsal*/ folder."""
    try:
        folders = sorted(p for p in base.iterdir() if p.name.startswith("rehearsal") and p.is_dir())
    except OSError:
        return []
    return [run for folder in folders for run in find_runs(folder)]


def named(base: Path, runs: list[Path]) -> list[tuple[str, Path]]:
    """(name, folder): the folder's name, or its path under the results folder when two runs share a name."""
    counts = Counter(r.name for r in runs)
    return [(r.name if counts[r.name] == 1 else r.relative_to(base).as_posix(), r) for r in runs]


def collect(nn: str, request: dict) -> dict:
    kind, spec = experiment_file(nn)
    results = results_of(kind, spec)
    charts = [c for c in spec.get("charts", []) if isinstance(c, dict)] if isinstance(spec.get("charts"), list) else []
    metrics = request.get("metrics") or sorted({m for c in charts for m in c.get("metrics", []) if isinstance(m, str)})
    if not isinstance(metrics, list) or not metrics:
        raise ValueError(f"no metrics were asked for and the {kind} file's charts name none")
    patterns = [Pattern(m) for m in metrics]
    x_key = request.get("x") or next((c.get("x") for c in charts if c.get("x")), DEFAULT_X)
    if not isinstance(x_key, str):
        raise ValueError("x must be a metric name")
    runs = named(ROOT / results, find_runs(ROOT / results))
    most = request.get("maxPoints", 300)
    if isinstance(most, bool) or not isinstance(most, int) or most < 2:
        raise ValueError("maxPoints must be a whole number of at least 2")
    most = min(most, 2000)
    rehearsal = read_json(ROOT / results / "launch_rehearsal.json") or {}
    planned = [n for n in ((rehearsal.get("plan") or {}).get("run_names") or []) if isinstance(n, str)]
    if len(set(planned) | {name for name, _ in runs}) > 12:
        most = min(most, 120)
    out_runs, series = [], []
    for name, run in runs:
        primary = from_metrics_jsonl(run / "metrics.jsonl", patterns, x_key)
        fallback = None
        latest = None
        chosen = dict(primary.data)
        if not all(any(p.match(k) for k in primary.data) for p in patterns):
            fallback = from_fallbacks(run, patterns)
            for key, points in fallback.data.items():
                if key not in chosen:
                    chosen[key] = points
        for key in sorted(chosen):
            points = sorted(chosen[key].items())
            if not points:
                continue
            latest = points[-1][0] if latest is None else max(latest, points[-1][0])
            series.append(dict(run=name, metric=key, points=[[x, compact(y)] for x, y in downsample([list(p) for p in points], most)]))
        out_runs.append(run_state(run, latest, name))
    for name in planned:
        if name not in {n for n, _ in runs}:
            out_runs.append(dict(name=name, state="waiting", step=None, steps=None, wandbUrl=None, updatedAt=None))
    return dict(ok=True, experiment=nn, runs=out_runs, series=series, readAt=round(time.time()))


def short(y) -> str:
    return f"{y:.4g}" if isinstance(y, float) else str(y)


def results_dir(text: str) -> str:
    """--results: a folder inside the repository, as a path relative to it."""
    path = Path(text) if Path(text).is_absolute() else ROOT / text
    try:
        rel = path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        raise ValueError(f"--results {text}: not a folder inside the repository ({ROOT})")
    if not path.is_dir():
        raise ValueError(f"--results {text}: no such folder")
    return rel.as_posix()


GROUP_ABOVE = 12   # more keys than this under one parent (02_generalisation/pose/...) are listed as one line with a *


def keys_text(nn: str, rehearsal: bool = False, results: str | None = None) -> str:
    """The --keys listing (the module's docstring)."""
    if results is None:
        kind, spec = experiment_file(nn)
        results = results_of(kind, spec)
        source = f"notes/journal-writeups/{nn}.{kind}.json"
    else:
        source = "--results"
    base = ROOT / results
    if not base.is_dir():
        raise ValueError(f"the results folder {results} does not exist (yet)")
    runs = named(base, rehearsal_runs(base) if rehearsal else find_runs(base))
    everything = [Pattern("*")]
    found: dict[str, dict] = {}
    states = []
    for name, run in runs:
        chosen = {k: (v, False) for k, v in from_metrics_jsonl(run / "metrics.jsonl", everything, DEFAULT_X).data.items()}
        for key, points in from_fallbacks(run, everything).data.items():
            chosen.setdefault(key, (points, True))
        latest = None
        for key, (points, fallback) in chosen.items():
            if not points:
                continue
            xs = sorted(points)
            latest = xs[-1] if latest is None else max(latest, xs[-1])
            k = found.setdefault(key, dict(runs=0, points=0, lo=xs[0], hi=xs[-1], example=None, fallback=False))
            k["runs"] += 1
            k["points"] += len(xs)
            k["lo"], k["hi"] = min(k["lo"], xs[0]), max(k["hi"], xs[-1])
            k["fallback"] |= fallback
            if k["example"] is None or len(xs) > k["example"][0]:
                k["example"] = (len(xs), name, points[xs[0]], points[xs[-1]])
        states.append(run_state(run, latest, name))
    # a family of many keys (one per pose) is one line, as a chart would ask for it
    parents = Counter(key.rsplit("/", 1)[0] for key in found if key.count("/") >= 2)
    lines = {}
    for key in sorted(found):
        parent = key.rsplit("/", 1)[0]
        if key.count("/") >= 2 and parents[parent] > GROUP_ABOVE:
            group = f"{parent}/*"
            k = found[key]
            g = lines.setdefault(group, dict(runs=0, points=0, lo=k["lo"], hi=k["hi"], example=None, fallback=False, keys=0))
            g["keys"] += 1
            g["runs"] = max(g["runs"], k["runs"])
            g["points"] += k["points"]
            g["lo"], g["hi"] = min(g["lo"], k["lo"]), max(g["hi"], k["hi"])
            g["fallback"] |= k["fallback"]
            g["example"] = g["example"] or (k["example"][0], f"{key.rsplit('/', 1)[1]} in {k['example'][1]}", *k["example"][2:])
        else:
            lines[key] = found[key]
    where = f"{results}/rehearsal*/" if rehearsal else results
    out = []
    if rehearsal:
        out.append(f"REHEARSAL runs of experiment {nn}: {len(runs)} toy runs under {where} (a few steps each), so the keys and how "
                   "often they are logged are real, the values are not.")
    else:
        out.append(f"Metrics logged by the runs of experiment {nn}: {len(runs)} runs under {where}.")
    out.append(f"Results folder from {source}. Read with tools/journal_metrics.py {nn} --keys{' --rehearsal' if rehearsal else ''}, "
               f"{time.strftime('%Y-%m-%d %H:%M')}.")
    out.append("Per key: how many runs logged it, its points in all runs, the steps from first to last, and its first and last "
               "value in one run (the one with the most points). (log) = read from heldout_curve.jsonl or train.log, "
               "not metrics.jsonl; x is 03_training/step.")
    out.append("")
    if not lines:
        out.append("No metrics: none of these runs has logged anything yet." if runs else "No run folders were found.")
    width = max((len(k) for k in lines), default=0)
    for key, k in lines.items():
        count, run, first, last = k["example"]
        many = f" ({k['keys']} keys)" if "keys" in k else ""
        out.append(f"{key:<{width}}  {k['runs']:>3} runs {k['points']:>7} points  steps {short(k['lo'])}..{short(k['hi'])}  "
                   f"{short(first)} -> {short(last)} ({run}){many}{' (log)' if k['fallback'] else ''}")
    out.append("")
    out.append(f"Runs ({len(runs)}):")
    width = max((len(s["name"]) for s in states), default=0)
    for s in states:
        step = "?" if s["step"] is None else short(s["step"])
        steps = "?" if s["steps"] is None else short(s["steps"])
        out.append(f"{s['name']:<{width}}  {s['state']:<8}  step {step}/{steps}  {s['wandbUrl'] or 'no W&B address'}")
    return "\n".join(out) + "\n"


def keys_main(argv: list[str]) -> int:
    usage = "usage: python3 tools/journal_metrics.py NN --keys [--rehearsal] [--results DIR]"
    try:
        args = [a for a in argv if a not in ("--keys", "--rehearsal")]
        results = None
        if "--results" in args:
            i = args.index("--results")
            if i + 1 >= len(args):
                raise ValueError(usage)
            results = results_dir(args[i + 1])
            del args[i:i + 2]
        if len(args) != 1 or not NN.match(args[0]):
            raise ValueError(usage)
        sys.stdout.write(keys_text(args[0], "--rehearsal" in argv, results))
        return 0
    except (ValueError, OSError) as error:
        print(f"journal_metrics.py --keys: {error}", file=sys.stderr)
        return 1


def main(argv: list[str]) -> int:
    if "--keys" in argv:
        return keys_main(argv)
    try:
        if len(argv) != 1 or not NN.match(argv[0]):
            raise ValueError("usage: python3 tools/journal_metrics.py NN, with a JSON request on stdin (may be empty)")
        text = "" if sys.stdin is None or sys.stdin.isatty() else sys.stdin.read()
        request = json.loads(text) if text.strip() else {}
        if not isinstance(request, dict):
            raise ValueError("the request must be a JSON object")
        payload = collect(argv[0], request)
    except (ValueError, OSError, json.JSONDecodeError) as error:
        payload = dict(ok=False, error=str(error))
    except Exception as error:   # the journal always gets its one line
        payload = dict(ok=False, error=f"{type(error).__name__}: {error}")
    sys.stdout.write("@@metrics " + json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
