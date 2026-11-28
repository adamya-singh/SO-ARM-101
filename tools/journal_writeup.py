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

The journal's address comes from JOURNAL_URL (default: the laptop's tailnet address).
"""
import json
import os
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
    return args or sorted(p.stem for p in DIR.glob("[0-9]*.json"))


# What a new record must say. The journal itself accepts less and fills the gaps silently (a record without a
# picture gets the same stacked blocks as every other one), so the check is here.
RECORD_FIELDS = {
    "question": "what the experiment asks",
    "direction": "the lane it belongs to (`record` shows the ones in use)",
    "when": "the date, YYYY-MM-DD",
    "status": "running, or planned when it is written down but not started",
    "details": "the setup in a few sentences",
    "buildsOn": "ids of the experiments it grew out of, as strings, the main one first",
    "picture": "the 3D scene on the front of its card (`pictures` lists them)",
}


def pictures():
    """The card pictures in use: name -> the latest experiment that has it."""
    return {e["picture"]: e for e in call("GET", "/api/experiments")["data"]["experiments"] if e.get("picture")}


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
    elif command == "update":
        call("POST", "/api/experiments", {"op": "update", "id": args[0], "patch": json.loads(Path(args[1]).read_text())})
        print(f"{args[0]}: record updated")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
