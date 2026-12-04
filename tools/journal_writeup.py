#!/usr/bin/env python3
"""Check and upload experiment write-ups to the Agentic Journal.

A write-up is notes/journal-writeups/<NN>.json (NN = the experiment's number in the journal's
record). It fills the "Write-up" tab of that experiment's workspace.
The fields and their limits are in notes/journal-writeups/README.md.

  python tools/journal_writeup.py check [NN ...]   validate files (all of them when none is named)
  python tools/journal_writeup.py put NN [NN ...]  validate, then upload
  python tools/journal_writeup.py put --all
  python tools/journal_writeup.py get NN           print what the journal has
  python tools/journal_writeup.py record           list the journal's experiments
  python tools/journal_writeup.py add FILE.json    create a record; every field of RECORD_FIELDS is required
  python tools/journal_writeup.py pictures         list the card pictures in use, with an experiment that has each
  python tools/journal_writeup.py update NN FILE.json   patch a record's fields (status, answer, numbers, ...)
  python tools/journal_writeup.py launch NN        check NN.launch.json and its rehearsal, then give the journal the plan
                                                   to send it (the experiment shows as ready; nothing is queued)
  python tools/journal_writeup.py launch-status NN print what the journal has about sending NN
  python tools/journal_writeup.py charts NN        check NN.charts.json (the charts beside the write-up), then upload it
  python tools/journal_writeup.py charts NN --take FILE [--results DIR]
                                                   build NN.charts.json from FILE ({"charts": [...]}, what the analysis
                                                   chose), keeping the results folder and W&B address the experiment
                                                   has (else DIR), check it, write it and upload it. A charts file may
                                                   name the experiment's baseline, {"baseline": {"label", "runs": [names
                                                   on W&B]}}: the journal draws it on every chart; it is kept when the
                                                   analysis chooses the charts again
  python tools/journal_writeup.py charts-check [NN ...]   validate charts files (all of them when none is named)

The journal's address comes from JOURNAL_URL (default: the laptop's tailnet address).
"""
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

URL = os.environ.get("JOURNAL_URL", "https://ubuntu-laptop.taile85e97.ts.net").rstrip("/")
DIR = Path(__file__).resolve().parent.parent / "notes" / "journal-writeups"
RESULTS = {"held", "failed", "half", "open"}
STAGES = {"done", "trouble", "running", "waiting"}
MARKS = {"", "baseline", "ours"}
KINDS = {"text", "listing", "table", "figure", "command", "files", "predictions", "checks", "next"}
TONES = {"accent", "blue", "soft", "grey", "good", "bad", "warn"}
TOP = {"question": 600, "measure": 600, "outcome": 600, "setup": 2500, "meaning": 1500, "lesson": 600, "log": 6000}


def problems(w):
    out = []

    def text(where, value, limit, need=False):
        if not isinstance(value, str):
            out.append(f"{where}: must be text")
        elif len(value.strip()) > limit:
            out.append(f"{where}: {len(value.strip())} characters, the limit is {limit}")
        elif need and not value.strip():
            out.append(f"{where}: is empty")

    def keys(where, obj, allowed):
        if not isinstance(obj, dict):
            out.append(f"{where}: must be an object")
            return False
        for key in set(obj) - set(allowed):
            out.append(f"{where}: unknown field '{key}'")
        return True

    def items(where, value, most):
        if not isinstance(value, list):
            out.append(f"{where}: must be a list")
            return []
        if len(value) > most:
            out.append(f"{where}: {len(value)} items, the limit is {most}")
        return value

    def checks(where, value):
        for i, c in enumerate(items(where, value, 16)):
            if keys(f"{where}[{i}]", c, ("text", "ok")):
                text(f"{where}[{i}].text", c.get("text", ""), 400, True)
                if not isinstance(c.get("ok"), bool):
                    out.append(f"{where}[{i}].ok: must be true or false")

    if not keys("writeup", w, (*TOP, "parts", "trust", "next", "run", "post")):
        return out
    for key, limit in TOP.items():
        text(key, w.get(key, ""), limit)
    for i, p in enumerate(items("parts", w.get("parts", []), 8)):
        at = f"parts[{i}]"
        if not keys(at, p, ("title", "why", "did", "predictions", "table", "conclusion")):
            continue
        text(f"{at}.title", p.get("title", ""), 200, True)
        for key in ("why", "did", "conclusion"):
            text(f"{at}.{key}", p.get(key, ""), 800)
        for j, pr in enumerate(items(f"{at}.predictions", p.get("predictions", []), 8)):
            if keys(f"{at}.predictions[{j}]", pr, ("text", "result")):
                text(f"{at}.predictions[{j}].text", pr.get("text", ""), 300, True)
                if pr.get("result") not in RESULTS:
                    out.append(f"{at}.predictions[{j}].result: must be one of {sorted(RESULTS)}")
        table = p.get("table")
        if table is not None and keys(f"{at}.table", table, ("head", "rows")):
            head = items(f"{at}.table.head", table.get("head", []), 8)
            if not head:
                out.append(f"{at}.table.head: is empty")
            for cell in head:
                text(f"{at}.table.head", cell, 80)
            for j, row in enumerate(items(f"{at}.table.rows", table.get("rows", []), 24)):
                if not keys(f"{at}.table.rows[{j}]", row, ("cells", "mark")):
                    continue
                cells = row.get("cells", [])
                if not isinstance(cells, list) or len(cells) != len(head):
                    out.append(f"{at}.table.rows[{j}]: {len(cells) if isinstance(cells, list) else '?'} cells, the table has {len(head)} columns")
                    continue
                for cell in cells:
                    text(f"{at}.table.rows[{j}]", cell, 80)
                if row.get("mark", "") not in MARKS:
                    out.append(f"{at}.table.rows[{j}].mark: must be 'baseline', 'ours' or ''")
    checks("trust", w.get("trust", []))
    for i, n in enumerate(items("next", w.get("next", []), 6)):
        if keys(f"next[{i}]", n, ("title", "why")):
            text(f"next[{i}].title", n.get("title", ""), 200, True)
            text(f"next[{i}].why", n.get("why", ""), 400)
    run = w.get("run", {})
    def number(where, value, positive=False):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
            out.append(f"{where}: must be a number")
            return False
        if positive and value <= 0:
            out.append(f"{where}: must be above zero (the chart is on a log scale)")
        return True

    def toned(where, obj):
        if obj.get("tone", "accent") not in TONES:
            out.append(f"{where}.tone: must be one of {sorted(TONES)}")

    def level_marks(where, value, log):
        for i, m in enumerate(items(where, value, 4)):
            if keys(f"{where}[{i}]", m, ("y", "label")):
                number(f"{where}[{i}].y", m.get("y"), log)
                text(f"{where}[{i}].label", m.get("label", ""), 60)

    def figure(at, f):
        kind = f.get("type") if isinstance(f, dict) else None
        if kind == "bars" and keys(at, f, ("type", "of", "rows")):
            ok = number(f"{at}.of", f.get("of"), True)
            for i, r in enumerate(items(f"{at}.rows", f.get("rows", []), 12)):
                if keys(f"{at}.rows[{i}]", r, ("label", "value", "note", "tone", "strong")):
                    text(f"{at}.rows[{i}].label", r.get("label", ""), 60, True)
                    text(f"{at}.rows[{i}].note", r.get("note", ""), 40)
                    toned(f"{at}.rows[{i}]", r)
                    if number(f"{at}.rows[{i}].value", r.get("value")) and ok and not 0 <= r["value"] <= f["of"]:
                        out.append(f"{at}.rows[{i}].value: must be between 0 and {f['of']}")
        elif kind == "lines" and keys(at, f, ("type", "x", "log", "series", "marks", "callouts")):
            log = bool(f.get("log", False))
            text(f"{at}.x", f.get("x", ""), 60)
            series = items(f"{at}.series", f.get("series", []), 6)
            if not series:
                out.append(f"{at}.series: is empty")
            for i, s in enumerate(series):
                if not keys(f"{at}.series[{i}]", s, ("name", "tone", "dashed", "thin", "points", "end")):
                    continue
                text(f"{at}.series[{i}].name", s.get("name", ""), 60, True)
                text(f"{at}.series[{i}].end", s.get("end", ""), 40)
                toned(f"{at}.series[{i}]", s)
                points = items(f"{at}.series[{i}].points", s.get("points", []), 400)
                if len(points) < 2:
                    out.append(f"{at}.series[{i}].points: a line needs at least 2 points")
                for j, point in enumerate(points):
                    if not isinstance(point, list) or len(point) != 2:
                        out.append(f"{at}.series[{i}].points[{j}]: must be [x, y]")
                    else:
                        number(f"{at}.series[{i}].points[{j}] x", point[0])
                        number(f"{at}.series[{i}].points[{j}] y", point[1], log)
            level_marks(f"{at}.marks", f.get("marks", []), log)
            for i, c in enumerate(items(f"{at}.callouts", f.get("callouts", []), 3)):
                if keys(f"{at}.callouts[{i}]", c, ("x", "y", "label", "tone")):
                    number(f"{at}.callouts[{i}].x", c.get("x"))
                    number(f"{at}.callouts[{i}].y", c.get("y"), log)
                    text(f"{at}.callouts[{i}].label", c.get("label", ""), 60, True)
                    toned(f"{at}.callouts[{i}]", c)
        elif kind == "outcomes" and keys(at, f, ("type", "column", "legend", "rows")):
            text(f"{at}.column", f.get("column", ""), 40)
            codes = set()
            for i, one in enumerate(items(f"{at}.legend", f.get("legend", []), 6)):
                if keys(f"{at}.legend[{i}]", one, ("code", "label", "tone")):
                    if not isinstance(one.get("code"), str) or len(one["code"]) != 1:
                        out.append(f"{at}.legend[{i}].code: must be one character")
                    else:
                        codes.add(one["code"])
                    text(f"{at}.legend[{i}].label", one.get("label", ""), 40, True)
                    toned(f"{at}.legend[{i}]", one)
            wide = None
            for i, r in enumerate(items(f"{at}.rows", f.get("rows", []), 10)):
                if not keys(f"{at}.rows[{i}]", r, ("label", "cells", "total", "gap")):
                    continue
                text(f"{at}.rows[{i}].label", r.get("label", ""), 60, True)
                text(f"{at}.rows[{i}].total", r.get("total", ""), 20)
                cells = r.get("cells", [])
                if not isinstance(cells, list) or not cells or len(cells) > 16 or not all(isinstance(c, str) and len(c) <= 6 for c in cells):
                    out.append(f"{at}.rows[{i}].cells: must be 1 to 16 short strings of legend codes")
                    continue
                wide = wide or len(cells)
                if len(cells) != wide:
                    out.append(f"{at}.rows[{i}].cells: {len(cells)} cells, the first row has {wide}")
                for code in sorted(set("".join(cells)) - codes):
                    out.append(f"{at}.rows[{i}].cells: the outcome '{code}' is not in the legend")
        elif kind == "columns" and keys(at, f, ("type", "x", "log", "bars", "marks")):
            log = bool(f.get("log", False))
            text(f"{at}.x", f.get("x", ""), 60)
            bars = items(f"{at}.bars", f.get("bars", []), 24)
            if not bars:
                out.append(f"{at}.bars: is empty")
            for i, b in enumerate(bars):
                if keys(f"{at}.bars[{i}]", b, ("label", "value", "tone", "top")):
                    text(f"{at}.bars[{i}].label", b.get("label", ""), 20, True)
                    text(f"{at}.bars[{i}].top", b.get("top", ""), 12)
                    number(f"{at}.bars[{i}].value", b.get("value"), log)
                    toned(f"{at}.bars[{i}]", b)
            level_marks(f"{at}.marks", f.get("marks", []), log)
        elif kind not in ("bars", "lines", "outcomes", "columns"):
            out.append(f"{at}.type: must be 'bars', 'lines', 'outcomes' or 'columns'")

    def blocks(where, value):
        for i, b in enumerate(items(where, value, 8)):
            at = f"{where}[{i}]"
            kind = b.get("kind") if isinstance(b, dict) else None
            if kind in ("text", "command") and keys(at, b, ("kind", "text")):
                text(f"{at}.text", b.get("text", ""), 1200 if kind == "text" else 600, True)
            elif kind == "listing" and keys(at, b, ("kind", "text")):
                if not isinstance(b.get("text"), str) or not 1 <= len(b["text"]) <= 2400:
                    out.append(f"{at}.text: must be 1 to 2400 characters")
            elif kind == "table" and keys(at, b, ("kind", "head", "rows")):
                head = items(f"{at}.head", b.get("head", []), 8)
                if not head:
                    out.append(f"{at}.head: is empty (use empty strings for a table with no heading)")
                for j, row in enumerate(items(f"{at}.rows", b.get("rows", []), 24)):
                    if not isinstance(row, list) or len(row) != len(head):
                        out.append(f"{at}.rows[{j}]: {len(row) if isinstance(row, list) else '?'} cells, the table has {len(head)} columns")
                    else:
                        for cell in row:
                            text(f"{at}.rows[{j}]", cell, 120)
            elif kind == "figure" and keys(at, b, ("kind", "figure", "caption")):
                text(f"{at}.caption", b.get("caption", ""), 500)
                figure(f"{at}.figure", b.get("figure"))
            elif kind == "files" and keys(at, b, ("kind", "files")):
                listed = items(f"{at}.files", b.get("files", []), 24)
                if not listed:
                    out.append(f"{at}.files: is empty")
                for j, f in enumerate(listed):
                    if keys(f"{at}.files[{j}]", f, ("path", "note")):
                        text(f"{at}.files[{j}].path", f.get("path", ""), 300, True)
                        text(f"{at}.files[{j}].note", f.get("note", ""), 160)
            elif kind == "predictions" and keys(at, b, ("kind", "items")):
                made = items(f"{at}.items", b.get("items", []), 8)
                if not made:
                    out.append(f"{at}.items: is empty")
                for j, pr in enumerate(made):
                    if keys(f"{at}.items[{j}]", pr, ("text", "result")):
                        text(f"{at}.items[{j}].text", pr.get("text", ""), 300, True)
                        if pr.get("result") not in RESULTS:
                            out.append(f"{at}.items[{j}].result: must be one of {sorted(RESULTS)}")
            elif kind == "checks" and keys(at, b, ("kind", "items")):
                if not b.get("items"):
                    out.append(f"{at}.items: is empty")
                checks(f"{at}.items", b.get("items", []))
            elif kind == "next" and keys(at, b, ("kind", "items")):
                after = items(f"{at}.items", b.get("items", []), 6)
                if not after:
                    out.append(f"{at}.items: is empty")
                for j, n in enumerate(after):
                    if keys(f"{at}.items[{j}]", n, ("title", "why")):
                        text(f"{at}.items[{j}].title", n.get("title", ""), 200, True)
                        text(f"{at}.items[{j}].why", n.get("why", ""), 400)
            elif kind not in KINDS:
                out.append(f"{at}.kind: must be one of {sorted(KINDS)}")

    def post(p):
        if not keys("post", p, ("title", "tldr", "sections")):
            return
        text("post.title", p.get("title", ""), 200)
        text("post.tldr", p.get("tldr", ""), 500)
        sections = items("post.sections", p.get("sections", []), 12)
        if not sections:
            out.append("post.sections: is empty")
        for i, s in enumerate(sections):
            at = f"post.sections[{i}]"
            if keys(at, s, ("name", "gist", "story", "detail")):
                text(f"{at}.name", s.get("name", ""), 60, True)
                text(f"{at}.gist", s.get("gist", ""), 320, True)
                blocks(f"{at}.story", s.get("story", []))
                blocks(f"{at}.detail", s.get("detail", []))

    if w.get("post") is not None:
        post(w["post"])
    if keys("run", run, ("state", "line", "watch", "command", "stages", "housekeeping", "files")):
        text("run.state", run.get("state", ""), 120)
        text("run.line", run.get("line", ""), 300)
        text("run.command", run.get("command", ""), 600)
        for i, t in enumerate(items("run.watch", run.get("watch", []), 8)):
            if keys(f"run.watch[{i}]", t, ("title", "note", "href")):
                text(f"run.watch[{i}].title", t.get("title", ""), 80, True)
                text(f"run.watch[{i}].note", t.get("note", ""), 160)
                href = t.get("href", "")
                if href and not href.startswith(("http://", "https://")):
                    out.append(f"run.watch[{i}].href: must be an http(s) address or empty")
        for i, s in enumerate(items("run.stages", run.get("stages", []), 24)):
            if keys(f"run.stages[{i}]", s, ("name", "note", "state")):
                text(f"run.stages[{i}].name", s.get("name", ""), 80, True)
                text(f"run.stages[{i}].note", s.get("note", ""), 300)
                if s.get("state") not in STAGES:
                    out.append(f"run.stages[{i}].state: must be one of {sorted(STAGES)}")
        checks("run.housekeeping", run.get("housekeeping", []))
        for i, f in enumerate(items("run.files", run.get("files", []), 24)):
            if keys(f"run.files[{i}]", f, ("path", "note")):
                text(f"run.files[{i}].path", f.get("path", ""), 300, True)
                text(f"run.files[{i}].note", f.get("note", ""), 160)
    return out


def call(method, path, body=None):
    request = urllib.request.Request(URL + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            answer = json.load(response)
    except urllib.error.HTTPError as error:
        answer = json.load(error)
    if not answer.get("success"):
        raise SystemExit(f"The journal refused: {answer.get('error')}")
    return answer


def load(number):
    path = DIR / f"{number}.json"
    if not path.exists():
        raise SystemExit(f"No write-up file {path}")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise SystemExit(f"{path}: not valid JSON ({error})")


def numbers(args):
    return args or sorted(p.stem for p in DIR.glob("[0-9]*.json") if p.stem.isdigit())   # not NN.launch.json, NN.charts.json


# What a new record must say. The journal itself accepts less and fills the gaps silently (a record without a
# picture gets the same stacked blocks as every other one), so the check is here.
RECORD_FIELDS = {
    "question": "what the experiment asks",
    "direction": "the lane it belongs to (`record` shows the ones in use)",
    "when": "the date, YYYY-MM-DD",
    "status": "running; ready when it is prepared and rehearsed but not queued (`launch`); planned when it is written down but not started",
    "details": "the setup in a few sentences",
    "buildsOn": "ids of the experiments it grew out of, as strings, the main one first",
    "picture": "the 3D scene on the front of its card (`pictures` lists them)",
}


def pictures():
    """The card pictures in use: name -> the latest experiment that has it."""
    return {e["picture"]: e for e in call("GET", "/api/experiments")["data"]["experiments"] if e.get("picture")}


# A prepared experiment (AGENTS.md, "Prepared, not queued"): notes/journal-writeups/<NN>.launch.json names the queue
# script and the live charts; tools/queue_rehearse.sh writes <results>/launch_rehearsal.json; `launch NN` sends the
# journal a LaunchPlan, and the journal later runs tools/journal_launch.sh over SSH when the user presses send.
ROOT = Path(os.environ.get("JOURNAL_LAUNCH_ROOT") or Path(__file__).resolve().parent.parent)
LAUNCH_FIELDS = ("experiment", "project", "machine", "script", "args", "results", "wandb", "charts", "rootEnv")
CHART_FIELDS = ("key", "title", "caption", "metrics", "x", "runs", "lineBy", "log", "good", "marks")
# A chart may also say how it draws the experiment's baseline (2026-12-04): "same" (or nothing) is its own metric of the
# baseline runs, "none" is no line (its baseline is one of its marks), a list of metrics is their mean.
CHART_OPTIONAL = ("baseline",)
SECTIONS = ("01_outcome/", "02_generalisation/", "03_training/", "04_throughput/", "05_phases/")


def chart_problems(charts, most, caption, metrics_most, key_pattern=False):
    """What is wrong with a list of live charts (a launch file's, at most 6 with captions of 200 characters and 12 metrics
    each; a charts file's, at most 8, 300 and 8, with keys the journal accepts)."""
    out = []
    if not isinstance(charts, list):
        return ["charts: must be a list"]
    if len(charts) > most:
        out.append(f"charts: {len(charts)} charts, the limit is {most}")
    keys = set()
    for i, c in enumerate(charts):
        at = f"charts[{i}]"
        if not isinstance(c, dict):
            out.append(f"{at}: must be an object")
            continue
        out += [f"{at}: unknown field '{k}'" for k in sorted(set(c) - set(CHART_FIELDS) - set(CHART_OPTIONAL))]
        if "baseline" in c:
            b = c["baseline"]
            if b not in ("same", "none") and not (isinstance(b, list) and 1 <= len(b) <= 8
                                                  and all(isinstance(m, str) and m.startswith(SECTIONS) and "*" not in m for m in b)):
                out.append(f"{at}.baseline: must be 'same', 'none' or 1 to 8 exact metric names (their mean is the baseline's line)")
        out += [f"{at}: missing field '{k}'" for k in CHART_FIELDS if k not in c]
        if not isinstance(c.get("key"), str) or not c["key"] or c["key"] in keys:
            out.append(f"{at}.key: must be non-empty and unique")
        elif key_pattern and not CHART_KEY.fullmatch(c["key"]):
            out.append(f"{at}.key: must be 1 to 40 letters, digits, '-' or '_'")
        keys.add(c.get("key"))
        for key, limit in (("title", 80), ("caption", caption)):
            if not isinstance(c.get(key), str) or len(c[key].strip()) > limit or (key == "title" and not c[key].strip()):
                out.append(f"{at}.{key}: must be text of at most {limit} characters{' and not empty' if key == 'title' else ''}")
        metrics = c.get("metrics")
        if not isinstance(metrics, list) or not metrics or len(metrics) > metrics_most:
            out.append(f"{at}.metrics: must list 1 to {metrics_most} metric names")
        else:
            for m in metrics:
                if not isinstance(m, str) or not m.startswith(SECTIONS) or m.count("*") > 1:
                    out.append(f"{at}.metrics: {m!r} must be a numbered W&B key with at most one '*'")
        if not isinstance(c.get("x"), str) or not c["x"]:
            out.append(f"{at}.x: must be the name of the x axis metric")
        if not isinstance(c.get("runs"), str):
            out.append(f"{at}.runs: must be text (empty for every run)")
        if c.get("lineBy") not in ("run", "metric"):
            out.append(f"{at}.lineBy: must be 'run' or 'metric'")
        if not isinstance(c.get("log"), bool):
            out.append(f"{at}.log: must be true or false")
        if c.get("good") not in ("down", "up", ""):
            out.append(f"{at}.good: must be 'down', 'up' or ''")
        marks = c.get("marks")
        if not isinstance(marks, list) or len(marks) > 4:
            out.append(f"{at}.marks: must be a list of at most 4 levels")
        else:
            for j, m in enumerate(marks):
                ok = isinstance(m, dict) and set(m) == {"y", "label"} and isinstance(m["y"], (int, float)) and not isinstance(m["y"], bool) \
                    and isinstance(m["label"], str) and len(m["label"]) <= 60 and (not c.get("log") or m["y"] > 0)
                if not ok:
                    out.append(f"{at}.marks[{j}]: must be {{y: number (above zero on a log chart), label: text of at most 60 characters}}")
    return out


def launch_problems(nn, launch):
    """What is wrong with a launch file (an empty list when it is fine)."""
    out = []
    if not isinstance(launch, dict):
        return ["the launch file must be a JSON object"]
    out += [f"unknown field '{k}'" for k in sorted(set(launch) - set(LAUNCH_FIELDS))]
    if str(launch.get("experiment")) != str(nn):
        out.append(f"experiment is {launch.get('experiment')!r}, the file is for {nn}")
    for key in ("project", "machine", "script", "results"):
        if not isinstance(launch.get(key), str) or not launch[key].strip():
            out.append(f"{key}: must be non-empty text")
    for key in ("script", "results"):
        value = launch.get(key)
        if isinstance(value, str) and (value.startswith("/") or ".." in Path(value).parts):
            out.append(f"{key}: must be a path inside the repository")
    if isinstance(launch.get("script"), str) and not launch["script"].endswith(".sh"):
        out.append("script: must be a bash queue script (.sh)")
    args = launch.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        out.append("args: must be a list of strings")
    elif {"--front", "--dry-run", "--json"} & set(args):
        out.append("args: --front, --dry-run and --json are added by the tools, not listed")
    if "rootEnv" in launch and not (isinstance(launch["rootEnv"], str) and launch["rootEnv"].replace("_", "").isalnum()):
        out.append("rootEnv: must be the name of an environment variable")
    wandb = launch.get("wandb")
    if not isinstance(wandb, dict) or set(wandb) != {"entity", "project", "group"} or not all(isinstance(v, str) and v for v in wandb.values()):
        out.append("wandb: must be {entity, project, group}, all non-empty text")
    return out + chart_problems(launch.get("charts", []), 6, 200, 12)


# The charts beside the write-up (2026-12-02): notes/journal-writeups/<NN>.charts.json, for any experiment, launch file or
# not. tools/journal_metrics.py reads its results folder and charts; `charts NN` gives them to the journal, which draws
# them live from the runs' files and links the W&B group.
CHARTS_FIELDS = ("experiment", "results", "wandb", "charts")
# The runs the experiment is compared against (2026-12-04): {"label": "52M ACT baseline", "runs": [their names on W&B, in
# the same project]}. The journal reads them from W&B and draws them on every chart as one dashed line.
CHARTS_OPTIONAL = ("baseline",)
CHART_KEY = re.compile(r"[\w-]{1,40}", re.A)


def wandb_problems(wandb):
    if not isinstance(wandb, dict) or set(wandb) != {"entity", "project", "group"} or not all(isinstance(v, str) for v in wandb.values()):
        return ["wandb: must be {entity, project, group}, all text"]
    return [f"wandb.{k}: must not be empty" for k in ("entity", "project") if not wandb[k].strip()]


def charts_problems(nn, spec):
    """What is wrong with a charts file (an empty list when it is fine)."""
    if not isinstance(spec, dict):
        return ["the charts file must be a JSON object"]
    out = [f"unknown field '{k}'" for k in sorted(set(spec) - set(CHARTS_FIELDS) - set(CHARTS_OPTIONAL))]
    if "baseline" in spec:
        b = spec["baseline"]
        if not (isinstance(b, dict) and set(b) == {"label", "runs"} and isinstance(b["label"], str) and 0 < len(b["label"].strip()) <= 60
                and isinstance(b["runs"], list) and 1 <= len(b["runs"]) <= 8
                and all(isinstance(r, str) and 0 < len(r.strip()) <= 200 for r in b["runs"])):
            out.append("baseline: must be {label (at most 60 characters), runs (1 to 8 run names as W&B has them)}")
    out += [f"missing field '{k}'" for k in CHARTS_FIELDS if k not in spec]
    if str(spec.get("experiment")) != str(nn):
        out.append(f"experiment is {spec.get('experiment')!r}, the file is for {nn}")
    results = spec.get("results")
    if not isinstance(results, str) or not results.strip():
        out.append("results: must be non-empty text")
    elif results.startswith("/") or ".." in Path(results).parts:
        out.append("results: must be a path inside the repository")
    if "wandb" in spec:
        out += wandb_problems(spec["wandb"])
    return out + chart_problems(spec.get("charts", []), 8, 300, 8, key_pattern=True)


def read_spec(rel):
    """A JSON object from the repository, or None when the file is missing or unreadable."""
    try:
        value = json.loads((ROOT / rel).read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def default_wandb():
    """The project's W&B entity (from 75.launch.json) and project (tracking.PROJECT), with no group."""
    entity = ((read_spec("notes/journal-writeups/75.launch.json") or {}).get("wandb") or {}).get("entity")
    try:
        project = re.search(r'^PROJECT = "([^"]+)"', (ROOT / "src/so_arm101_v2/tracking.py").read_text(), re.M).group(1)
    except (OSError, AttributeError):
        project = None
    return {"entity": entity if isinstance(entity, str) and entity else "7adamyasingh-rutgers-university",
            "project": project or "so-arm101-v2-scaling", "group": ""}


def upload_charts(nn, spec, rel):
    """PUT the charts to the journal; a refusal or no answer is said plainly and exits non-zero, the file is kept."""
    body = {k: spec[k] for k in ("results", "wandb", "charts", "baseline") if k in spec}
    plain = {"results": spec["results"], "wandb": spec["wandb"],
             "charts": [{k: v for k, v in c.items() if k != "baseline"} if isinstance(c, dict) else c for c in spec["charts"]]}
    try:
        try:
            call("PUT", "/api/experiments/charts", {"id": nn, "charts": body})
        except SystemExit:
            if plain == body:
                raise
            # A journal from before 2026-12-04 refuses the baseline: the charts go up without it.
            call("PUT", "/api/experiments/charts", {"id": nn, "charts": plain})
            print(f"{nn}: the journal did not take the baseline; the charts were uploaded without it")
    except (SystemExit, OSError, ValueError) as error:
        raise SystemExit(f"{nn}: the charts were NOT uploaded ({error}). The file {rel} is kept; upload it when the journal "
                         f"is back with `python tools/journal_writeup.py charts {nn}`.")
    print(f"{nn}: charts uploaded ({len(spec['charts'])} charts)")


def take_charts(nn, taken_path, results_arg):
    """Build <NN>.charts.json from the analysis's {"charts": [...]}, check it, write it and upload it."""
    rel = f"notes/journal-writeups/{nn}.charts.json"
    try:
        taken = json.loads(Path(taken_path).read_text())
    except (OSError, ValueError) as error:
        raise SystemExit(f"{taken_path}: not readable JSON ({error}); {rel} was not written.")
    if not isinstance(taken, dict) or not isinstance(taken.get("charts"), list):
        raise SystemExit(f'{taken_path}: must be {{"charts": [...]}}; {rel} was not written.')
    if not taken["charts"]:
        print(f"{nn}: the analysis chose no charts (its runs logged no metrics); {rel} was left as it is.")
        return
    now, launch = read_spec(rel) or {}, read_spec(f"notes/journal-writeups/{nn}.launch.json") or {}
    results = next((r for r in (now.get("results"), launch.get("results")) if isinstance(r, str) and r.strip()), None)
    if results is None and results_arg:
        path = Path(results_arg) if Path(results_arg).is_absolute() else ROOT / results_arg
        try:
            results = path.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            raise SystemExit(f"--results {results_arg} is not inside the repository ({ROOT}); {rel} was not written.")
    if results is None:
        raise SystemExit(f"{nn} has no charts file or launch file naming its results folder: pass --results DIR. {rel} was not written.")
    wandb = next((w for w in (taken.get("wandb"), now.get("wandb"), launch.get("wandb")) if not wandb_problems(w)), None) or default_wandb()
    spec = {"experiment": str(nn), "results": results, "wandb": dict(wandb), "charts": taken["charts"]}
    # The baseline the experiment had stays (the analysis may name another), and a chart chosen again under the same key
    # keeps what it said about the baseline's line.
    baseline = next((b for b in (taken.get("baseline"), now.get("baseline")) if b), None)
    if baseline:
        spec["baseline"] = baseline
        before = {c.get("key"): c["baseline"] for c in now.get("charts", []) if isinstance(c, dict) and "baseline" in c}
        spec["charts"] = [dict(c, baseline=before[c["key"]]) if isinstance(c, dict) and "baseline" not in c and c.get("key") in before else c
                          for c in spec["charts"]]
    found = charts_problems(nn, spec)
    if found:
        raise SystemExit(f"The charts in {taken_path} have problems; {rel} was not written:\n" + "\n".join(f"  {p}" for p in found))
    (ROOT / rel).write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    print(f"{nn}: wrote {rel} ({len(spec['charts'])} charts, results {results}, W&B group {wandb['group'] or '(none)'})")
    upload_charts(nn, spec, rel)


def load_charts(nn):
    rel = f"notes/journal-writeups/{nn}.charts.json"
    if not (ROOT / rel).exists():
        raise SystemExit(f"No charts file {rel}")
    try:
        return rel, json.loads((ROOT / rel).read_text())
    except ValueError as error:
        raise SystemExit(f"{rel}: not valid JSON ({error})")


def committed(rel):
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", "--", rel], capture_output=True).returncode == 0
    return tracked and subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", rel], capture_output=True).returncode == 0


def launch_plan(nn):
    """The LaunchPlan the journal shows and later sends, from a valid launch file and a passed rehearsal of exactly it.

    rehearsal.sha256 is the sha256 of the queue script's bytes followed by the launch file's bytes (one hash, so it
    changes when either file changes); the rehearsal record keeps the two separate hashes that tools/journal_launch.sh checks.
    """
    rel = f"notes/journal-writeups/{nn}.launch.json"
    path = ROOT / rel
    if not path.exists():
        raise SystemExit(f"No launch file {rel}")
    try:
        launch = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise SystemExit(f"{rel}: not valid JSON ({error})")
    found = launch_problems(nn, launch)
    if found:
        raise SystemExit(f"{rel} has problems; nothing was sent:\n" + "\n".join(f"  {p}" for p in found))
    script = ROOT / launch["script"]
    if not script.is_file():
        raise SystemExit(f"The queue script {launch['script']} does not exist.")
    for name in (rel, launch["script"]):
        if not committed(name):
            raise SystemExit(f"{name} is not committed, or it has changes that are not committed; the PC would refuse to send it. Commit it and rehearse again.")
    record_path = ROOT / launch["results"] / "launch_rehearsal.json"
    if not record_path.exists():
        raise SystemExit(f"Not rehearsed: run tools/queue_rehearse.sh {nn} first.")
    rehearsal = json.loads(record_path.read_text())
    if rehearsal.get("ok") is not True:
        raise SystemExit(f"The last rehearsal did not pass ({launch['results']}/launch_rehearsal.json); fix the script and rehearse again.")
    script_bytes, launch_bytes = script.read_bytes(), path.read_bytes()
    if (rehearsal.get("sha256") or {}) != {"script": hashlib.sha256(script_bytes).hexdigest(), "launch": hashlib.sha256(launch_bytes).hexdigest()}:
        raise SystemExit("Rehearse again: the script or the launch file changed since the rehearsal.")
    plan = rehearsal.get("plan") or {}
    args = launch.get("args", [])
    return {
        "project": launch["project"], "machine": launch["machine"], "script": launch["script"], "args": args,
        "command": shlex.join(["bash", launch["script"], *args]),
        "jobs": plan["jobs"], "gpuHours": plan["gpu_hours"],
        "stages": [{"name": s["name"], "jobs": s["jobs"], "hours": s["hours"]} for s in plan["stages"]],
        "results": launch["results"],
        "rehearsal": {"at": rehearsal["at"], "ok": True, "sha256": hashlib.sha256(script_bytes + launch_bytes).hexdigest(),
                      "checks": [{"text": c["text"], "ok": bool(c["ok"])} for c in rehearsal.get("checks", [])]},
        "wandb": dict(launch["wandb"]),
        "charts": [{k: c[k] for k in CHART_FIELDS} for c in launch.get("charts", [])],
    }


def main(argv):
    if len(argv) < 1:
        raise SystemExit(__doc__)
    command, args = argv[0], argv[1:]
    if command in ("check", "put"):
        chosen = numbers([] if args == ["--all"] else args)
        if command == "put" and not args:
            raise SystemExit("Name the experiments to upload, or pass --all.")
        bad = 0
        for number in chosen:
            found = problems(load(number))
            for problem in found:
                print(f"{number}: {problem}")
            bad += bool(found)
        if bad:
            raise SystemExit(f"{bad} of {len(chosen)} write-ups have problems; nothing was uploaded.")
        if command == "check":
            print(f"{len(chosen)} write-ups are valid.")
            return
        for number in chosen:
            call("PUT", "/api/experiments/writeup", {"id": number, "writeup": load(number)})
            print(f"{number}: uploaded")
    elif command == "get":
        print(json.dumps(call("GET", f"/api/experiments/writeup?id={args[0]}")["data"], indent=2, ensure_ascii=False))
    elif command == "record":
        for e in call("GET", "/api/experiments")["data"]["experiments"]:
            print(e["id"], e["when"], e["direction"], e["status"], "|", e["question"])
    elif command == "pictures":
        for name, e in sorted(pictures().items()):
            print(f"{name:<14} {e['id']:>3}  {e['question'][:90]}")
    elif command == "add":
        record = json.loads(Path(args[0]).read_text())
        missing = [f"  {name}: {what}" for name, what in RECORD_FIELDS.items() if record.get(name) in (None, "", [])]
        if missing:
            raise SystemExit("Nothing was created. The record leaves out:\n" + "\n".join(missing))
        if record["picture"] not in pictures():
            print(f"Note: no other experiment uses the picture '{record['picture']}'; if the card shows the wrong scene, run `pictures`.")
        created = call("POST", "/api/experiments", {"op": "create", "experiment": record})["experiment"]
        print(f"Created experiment {created['id']}: {created['question']}")
    elif command == "launch":
        if len(args) != 1 or not args[0].isdigit():
            raise SystemExit("Usage: journal_writeup.py launch NN")
        plan = launch_plan(args[0])
        answer = call("PUT", "/api/experiments/launch", {"id": args[0], "plan": plan})
        print(json.dumps(answer, indent=2, ensure_ascii=False))
    elif command == "launch-status":
        if len(args) != 1 or not args[0].isdigit():
            raise SystemExit("Usage: journal_writeup.py launch-status NN")
        print(json.dumps(call("GET", f"/api/experiments/launch?id={args[0]}"), indent=2, ensure_ascii=False))
    elif command == "charts":
        if not args or not args[0].isdigit() or len(args) not in (1, 3, 5) or (len(args) > 1 and args[1] != "--take") \
                or (len(args) == 5 and args[3] != "--results"):
            raise SystemExit("Usage: journal_writeup.py charts NN [--take FILE [--results DIR]]")
        if len(args) > 1:
            take_charts(args[0], args[2], args[4] if len(args) == 5 else None)
            return
        rel, spec = load_charts(args[0])
        found = charts_problems(args[0], spec)
        if found:
            raise SystemExit(f"{rel} has problems; nothing was uploaded:\n" + "\n".join(f"  {p}" for p in found))
        upload_charts(args[0], spec, rel)
    elif command == "charts-check":
        chosen = args or sorted(p.name.split(".")[0] for p in (ROOT / "notes" / "journal-writeups").glob("[0-9]*.charts.json"))
        bad = 0
        for nn in chosen:
            rel, spec = load_charts(nn)
            found = charts_problems(nn, spec)
            for problem in found:
                print(f"{nn}: {problem}")
            bad += bool(found)
        if bad:
            raise SystemExit(f"{bad} of {len(chosen)} charts files have problems.")
        print(f"{len(chosen)} charts files are valid.")
    elif command == "update":
        call("POST", "/api/experiments", {"op": "update", "id": args[0], "patch": json.loads(Path(args[1]).read_text())})
        print(f"{args[0]}: record updated")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
