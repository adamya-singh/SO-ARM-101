#!/usr/bin/env python3
"""A fake task spooler (`tsp`) for rehearsing queue scripts without the real queue or the GPU (2026-12-01).

tools/queue_rehearse.sh and tests/test_journal_launch.py put a link named `tsp` to this file first on PATH. Nothing is
ever run: every call is recorded and the queue is a list in a state file. It understands what the queue scripts use:

  tsp [-L label] [-D id] [-d] [-n] [-E] [-g] [-f] [-m] [-B] [-N n] command...   queue a job, print its id
  tsp -u [id]      put that job first among the queued ones (the last added when no id)
  tsp -l           list the queue in order, in the real tool's layout
  tsp -s [id]      print the job's state ("queued")
  tsp -i [id]      print a line about the job

Anything else exits 2 with a message, so a script that needs more of tsp fails its rehearsal loudly.

Environment: FAKE_TSP_DIR (required: the state folder; without it the fake refuses to do anything, so it cannot be
mistaken for the real queue), FAKE_TSP_START (first id, default 100), FAKE_TSP_FOREIGN (that many jobs of somebody else
already queued when the state is created, default 0). The folder holds state.json and calls.jsonl, one line per call:
{"argv": [...], "action": "queue"|"urgent"|"list"|..., "id": <new or named id>, "label", "depends", "previous", "command"}.
"""
from __future__ import annotations

import fcntl
import json
import os
import sys
from pathlib import Path

FLAGS_ALONE = {"-n", "-E", "-g", "-f", "-m", "-B", "-d"}
FLAGS_WITH_VALUE = {"-L", "-D", "-N"}
ACTIONS_OPTIONAL_ID = {"-u", "-s", "-i"}


def fail(message: str, code: int = 2) -> None:
    print(f"fake tsp: {message}", file=sys.stderr)
    raise SystemExit(code)


def main(argv: list[str]) -> int:
    folder = os.environ.get("FAKE_TSP_DIR")
    if not folder:
        fail("FAKE_TSP_DIR is not set; this is the fake task spooler used by rehearsals and tests", 3)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = folder / "state.json"
        if path.exists():
            state = json.loads(path.read_text())
        else:
            state = dict(next=int(os.environ.get("FAKE_TSP_START", "100")), queue=[], jobs={})
            for _ in range(int(os.environ.get("FAKE_TSP_FOREIGN", "0"))):
                n = state["next"]; state["next"] += 1
                state["queue"].append(n)
                state["jobs"][str(n)] = dict(label="other", depends=None, previous=False, command=["sleep", "1"], foreign=True)
        record, out = run(argv, state)
        path.write_text(json.dumps(state, indent=1))
        with open(folder / "calls.jsonl", "a") as calls:
            calls.write(json.dumps(dict(argv=argv, **record)) + "\n")
    if out:
        print(out)
    return 0


def run(argv: list[str], state: dict) -> tuple[dict, str]:
    if not argv or argv == ["-l"]:
        lines = ["ID   State      Output               E-Level  Time   Command [run=0/1]"]
        for n in state["queue"]:
            job = state["jobs"][str(n)]
            dep = f"[{job['depends']}]&& " if job["depends"] else ("[-]&& " if job["previous"] else "")
            lines.append(f"{n:<4} {'queued':<10} (file)                       {dep}[{job['label'] or ''}]{' '.join(job['command'])}")
        return dict(action="list"), "\n".join(lines)
    if argv[0] in ACTIONS_OPTIONAL_ID:
        if len(argv) > 2:
            fail(f"{argv[0]} takes at most one id: {argv}")
        target = int(argv[1]) if len(argv) == 2 else (state["queue"][-1] if state["queue"] else None)
        if target is None or target not in state["queue"]:
            fail(f"job {target} is not queued", 1)
        if argv[0] == "-u":
            state["queue"].remove(target)
            state["queue"].insert(0, target)
            return dict(action="urgent", id=target), ""
        if argv[0] == "-s":
            return dict(action="state", id=target), "queued"
        return dict(action="info", id=target), f"Command: {' '.join(state['jobs'][str(target)]['command'])}"
    label, depends, previous, i = None, None, False, 0
    while i < len(argv) and argv[i].startswith("-"):
        flag = argv[i]
        if flag in FLAGS_WITH_VALUE:
            if i + 1 >= len(argv):
                fail(f"{flag} needs a value")
            value = argv[i + 1]
            if flag == "-L":
                label = value
            elif flag == "-D":
                if not value.isdigit():
                    fail(f"-D needs a job id, got {value!r}")
                depends = int(value)
            i += 2
        elif flag in FLAGS_ALONE:
            previous = previous or flag == "-d"
            i += 1
        else:
            fail(f"the fake does not know {flag} (a rehearsal supports -L -D -d -n -E -g -f -m -B -N, -u -l -s -i)")
    command = argv[i:]
    if not command:
        fail("no command to queue")
    n = state["next"]; state["next"] += 1
    state["queue"].append(n)
    state["jobs"][str(n)] = dict(label=label, depends=depends, previous=previous, command=command, foreign=False)
    return dict(action="queue", id=n, label=label, depends=depends, previous=previous, command=command), str(n)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
