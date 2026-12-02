#!/usr/bin/env python3
"""The live charts of a running experiment, for the Agentic Journal (2026-12-01). Read-only.

The journal runs it through tools/pc_read.sh (a sandbox with nothing writable and no network):

  echo '{"metrics": ["02_generalisation/heldout_start_90", "03_training/loss"], "x": "03_training/step", "maxPoints": 300}' \\
    | python3 tools/journal_metrics.py NN

An empty stdin means: the metrics named by the charts of notes/journal-writeups/<NN>.launch.json. A metric may contain
one `*` ("02_generalisation/pose/*"). It reads the runs under <results>/runs/*/ (results from the launch file) and prints
ONE line, `@@metrics {json}`:

  {"ok": true, "experiment": "75", "runs": [{"name", "state": "waiting|running|finished|failed", "step", "steps",
   "wandbUrl", "updatedAt"}], "series": [{"run", "metric", "points": [[x, y], ...]}], "readAt": <epoch s>}
  {"ok": false, "error": "..."}

Where the numbers come from, per run and metric: <run>/metrics.jsonl (every scalar the trainer logged, written by
so_arm101_v2.tracking since 2026-12-01); for runs without it, heldout_curve.jsonl (-> 02_generalisation/<key>, e.g.
heldout_start_90, and per_pose -> 02_generalisation/pose/<pose>) and the trainer's `VLA step N/M loss L grad G R samples/s wait W% eta E h` lines in train.log
(-> 03_training/loss, 03_training/grad_norm, 04_throughput/samples_per_s, 04_throughput/data_wait_fraction,
04_throughput/eta_hours). When the step goes back (a retry from an earlier checkpoint), the points after it are dropped.
Each series is cut to maxPoints (120 when there are more than 12 runs) by bucket means. Run names the rehearsed plan
lists (launch_rehearsal.json) that have no folder yet are listed as waiting. The state is from progress.json (status,
step, steps_target, wandb_url) and result.json; wandb.json supplies the W&B address too.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(os.environ.get("JOURNAL_LAUNCH_ROOT") or Path(__file__).resolve().parent.parent)
NN = re.compile(r"^[0-9]{2,3}$")
DEFAULT_X = "03_training/step"
TRAIN_LINE = re.compile(r"^VLA step (\d+)/(\d+) loss (\S+) grad (\S+) (\S+) samples/s wait (\d+)% eta (\S+) h", re.M)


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
            values = {"03_training/loss": float(m.group(3)), "03_training/grad_norm": float(m.group(4)),
                      "04_throughput/samples_per_s": float(m.group(5)), "04_throughput/data_wait_fraction": int(m.group(6)) / 100,
                      "04_throughput/eta_hours": float(m.group(7))}
        except ValueError:
            continue
        values = {k: v for k, v in values.items() if math.isfinite(v) and any(p.match(k) for p in patterns)}
        if values:
            log.add(int(m.group(1)), values)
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


def run_state(run: Path, latest_step):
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
    return dict(name=run.name, state=state, step=step if isinstance(step, (int, float)) else latest_step,
                steps=progress.get("steps_target"), wandbUrl=progress.get("wandb_url") or wandb.get("url"),
                updatedAt=round(max(times)) if times else None)


def collect(nn: str, request: dict) -> dict:
    launch_path = ROOT / "notes" / "journal-writeups" / f"{nn}.launch.json"
    launch = read_json(launch_path)
    if launch is None:
        raise ValueError(f"experiment {nn} has no readable launch file (notes/journal-writeups/{nn}.launch.json)")
    results = launch.get("results")
    if not isinstance(results, str) or not results or results.startswith("/") or ".." in Path(results).parts:
        raise ValueError("the launch file has no results folder inside the repository")
    charts = [c for c in launch.get("charts", []) if isinstance(c, dict)]
    metrics = request.get("metrics") or sorted({m for c in charts for m in c.get("metrics", []) if isinstance(m, str)})
    if not isinstance(metrics, list) or not metrics:
        raise ValueError("no metrics were asked for and the launch file's charts name none")
    patterns = [Pattern(m) for m in metrics]
    x_key = request.get("x") or next((c.get("x") for c in charts if c.get("x")), DEFAULT_X)
    if not isinstance(x_key, str):
        raise ValueError("x must be a metric name")
    folder = ROOT / results / "runs"
    runs = sorted((p for p in folder.iterdir() if p.is_dir()), key=lambda p: p.name) if folder.is_dir() else []
    most = request.get("maxPoints", 300)
    if isinstance(most, bool) or not isinstance(most, int) or most < 2:
        raise ValueError("maxPoints must be a whole number of at least 2")
    most = min(most, 2000)
    rehearsal = read_json(ROOT / results / "launch_rehearsal.json") or {}
    planned = [n for n in ((rehearsal.get("plan") or {}).get("run_names") or []) if isinstance(n, str)]
    if len(set(planned) | {r.name for r in runs}) > 12:
        most = min(most, 120)
    out_runs, series = [], []
    for run in runs:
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
            series.append(dict(run=run.name, metric=key, points=[[x, compact(y)] for x, y in downsample([list(p) for p in points], most)]))
        out_runs.append(run_state(run, latest))
    for name in planned:
        if name not in {r.name for r in runs}:
            out_runs.append(dict(name=name, state="waiting", step=None, steps=None, wandbUrl=None, updatedAt=None))
    return dict(ok=True, experiment=nn, runs=out_runs, series=series, readAt=round(time.time()))


def main(argv: list[str]) -> int:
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
