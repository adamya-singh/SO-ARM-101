#!/usr/bin/env python3
"""Prove a queue script before an experiment is marked ready to send from the journal, without the GPU (2026-12-01).

  tools/queue_rehearse.sh NN [--gpu-rehearsal-passed MARKER] [--keep]

Reads notes/journal-writeups/<NN>.launch.json and, with a FAKE task spooler (tools/fake_tsp.py) first on PATH:
  1. `bash <script> <args> --dry-run --json` must print one line `@@plan {"jobs", "gpu_hours", "stages": [{"name", "jobs",
     "hours"}], "results", "wandb_group", "run_names"}` and queue nothing;
  2. `bash <script> <args>` against a scratch results folder (QUEUE_ROOT_OVERRIDE, and the variable the launch file names
     in "rootEnv" if any) behind two jobs of somebody else: every -D names an id the script queued earlier, no -d, the
     analysis job (label `analysis`) is the last one and has no dependency, the jobs before it are as many as the plan's
     "jobs", QUEUED_JOBS=<first>-<last> and ANALYSIS_JOB=<id> are printed and match, nothing is moved forward;
  3. the same with `--front`: afterwards the script's jobs, the analysis included, are first in the queue in the order
     they were queued, ahead of the other jobs (the scripts do it with `tsp -u` on each id, last to first);
  and neither run touched the real results folder or QUEUE_LOG.txt. With --gpu-rehearsal-passed, the marker file of the
  GPU rehearsal (done through the real queue by a person) must exist too; that check is the FIRST in the record and
  says when the marker was written, so it is the first line under the journal's fold of checks.

Writes <results>/launch_rehearsal.json {"ok", "at", "sha256": {"script", "launch"}, "checks": [{"text", "ok"}], "plan"},
which tools/journal_launch.sh and tools/journal_writeup.py launch require. Exit 0 when every check passed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import journal_launch as jl  # noqa: E402

ROOT = jl.ROOT
FAKE = Path(__file__).resolve().parent / "fake_tsp.py"
TIMEOUT = float(os.environ.get("QUEUE_REHEARSE_TIMEOUT", "600"))


class Rehearsal:
    def __init__(self):
        self.checks: list[dict] = []

    def check(self, ok, text: str) -> bool:
        self.checks.append(dict(text=text[:400], ok=bool(ok)))
        print(f"  {'ok    ' if ok else 'FAILED'} {text}", flush=True)
        return bool(ok)


def snapshot(folder: Path) -> dict:
    """Name -> (size, mtime) of every file under a folder, the rehearsal record itself excluded."""
    if not folder.exists():
        return {}
    out = {}
    for path in folder.rglob("*"):
        if path.is_file() and path.name not in ("launch_rehearsal.json",) and not path.name.startswith(".launch_rehearsal.json."):
            st = path.stat()
            out[str(path.relative_to(folder))] = (st.st_size, st.st_mtime_ns)
    return out


def run_script(command, env, cwd):
    try:
        done = subprocess.run(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=TIMEOUT)
        return done.returncode, done.stdout, done.stderr
    except subprocess.TimeoutExpired as error:
        return None, error.stdout or "", f"timed out after {TIMEOUT:.0f} s"


def calls(folder: Path) -> list[dict]:
    path = folder / "calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def final_queue(folder: Path) -> tuple[list[int], dict]:
    path = folder / "state.json"
    if not path.exists():
        return [], {}
    state = json.loads(path.read_text())
    return state["queue"], state["jobs"]


def check_plan(r: Rehearsal, plan, launch: dict) -> bool:
    if not r.check(isinstance(plan, dict), "the dry run's @@plan line is a JSON object"):
        return False
    ok = r.check(isinstance(plan.get("jobs"), int) and not isinstance(plan.get("jobs"), bool) and plan["jobs"] > 0,
                 f"the plan names a number of jobs ({plan.get('jobs')!r}), the analysis job not counted")
    ok &= r.check(isinstance(plan.get("gpu_hours"), (int, float)) and plan["gpu_hours"] >= 0, f"the plan names its GPU hours ({plan.get('gpu_hours')!r})")
    stages = plan.get("stages")
    good = isinstance(stages, list) and stages and all(
        isinstance(s, dict) and isinstance(s.get("name"), str) and s["name"] and isinstance(s.get("jobs"), int)
        and isinstance(s.get("hours"), (int, float)) for s in stages)
    ok &= r.check(good, "the plan lists its stages, each with a name, a number of jobs and hours")
    if good and isinstance(plan.get("jobs"), int):
        ok &= r.check(sum(s["jobs"] for s in stages) == plan["jobs"],
                      f"the stages' jobs add up to the plan's jobs ({sum(s['jobs'] for s in stages)} vs {plan['jobs']})")
    ok &= r.check(plan.get("results") == launch["results"], f"the plan's results folder is the launch file's ({plan.get('results')!r})")
    group = (launch.get("wandb") or {}).get("group")
    ok &= r.check(plan.get("wandb_group") == group, f"the plan's W&B group is the launch file's ({plan.get('wandb_group')!r} vs {group!r})")
    names = plan.get("run_names")
    ok &= r.check(isinstance(names, list) and all(isinstance(n, str) and n for n in names), "the plan lists its run folder names")
    return ok


def check_queue(r: Rehearsal, mode: str, rc, out: str, err: str, folder: Path, plan: dict, foreign: int) -> list[int] | None:
    """Checks on one run of the script against the fake queue; returns the ids it queued, in order."""
    tag = f"[{mode}]"
    if not r.check(rc == 0, f"{tag} the script exits 0 (exit {rc}{'; ' + err.strip().splitlines()[-1][:200] if rc and err.strip() else ''})"):
        return None
    own = [c for c in calls(folder) if c.get("action") == "queue"]
    ids = [c["id"] for c in own]
    r.check(own, f"{tag} the script queued jobs through `tsp` on PATH ({len(own)})")
    if not own:
        return None
    seen, deps_ok, bad = set(), True, []
    for c in own:
        if c.get("depends") is not None and c["depends"] not in seen:
            deps_ok = False; bad.append(f"{c['id']} -D {c['depends']}")
        seen.add(c["id"])
    r.check(deps_ok, f"{tag} every -D names a job the script queued before it{'' if deps_ok else ' (' + ', '.join(bad[:5]) + ')'}")
    r.check(not any(c.get("previous") for c in own), f"{tag} no job uses -d (it would hang on whatever job was queued before, maybe another experiment's)")
    last = own[-1]
    r.check(last.get("label") == "analysis" and last.get("depends") is None and not last.get("previous"),
            f"{tag} the last job is the analysis job (label analysis) with no -D/-d (label {last.get('label')!r}, -D {last.get('depends')})")
    r.check(sum(1 for c in own if c.get("label") == "analysis") == 1, f"{tag} there is exactly one analysis job")
    r.check(len(own) - 1 == plan.get("jobs"), f"{tag} the jobs before the analysis ({len(own) - 1}) are as many as the plan says ({plan.get('jobs')})")
    lines = out.splitlines()
    queued = [l for l in lines if l.startswith("QUEUED_JOBS=")]
    analysis = [l for l in lines if l.startswith("ANALYSIS_JOB=")]
    r.check(len(queued) == 1 and queued[0] == f"QUEUED_JOBS={ids[0]}-{ids[-2] if len(ids) > 1 else ids[0]}",
            f"{tag} it prints QUEUED_JOBS=<first>-<last> of the jobs before the analysis ({queued[-1] if queued else 'missing'}; queued {ids[0]}-{ids[-2] if len(ids) > 1 else '?'})")
    r.check(len(analysis) == 1 and analysis[0] == f"ANALYSIS_JOB={ids[-1]}",
            f"{tag} it prints ANALYSIS_JOB=<id> of the analysis job ({analysis[-1] if analysis else 'missing'}; queued {ids[-1]})")
    counted = [l for l in lines if l.startswith("QUEUED_COUNT=")]
    if counted:
        r.check(counted[-1] == f"QUEUED_COUNT={len(ids) - 1}", f"{tag} its QUEUED_COUNT matches the jobs queued ({counted[-1]})")
    order, jobs = final_queue(folder)
    others = [n for n in order if jobs[str(n)].get("foreign")]
    urgent = [c for c in calls(folder) if c.get("action") == "urgent"]
    if mode == "end":
        r.check(not urgent, f"{tag} without --front nothing is moved forward ({len(urgent)} tsp -u)")
        r.check(order == others + ids, f"{tag} its jobs wait behind the {foreign} jobs already queued, in the order they were queued")
    else:
        r.check(order == ids + others, f"{tag} with --front its jobs, the analysis included, are first in the queue in the order they were queued, "
                                       f"ahead of the {foreign} jobs already there (queue now {order[:len(ids) + foreign]})")
    return ids


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment")
    parser.add_argument("--gpu-rehearsal-passed", metavar="MARKER", help="a file the GPU rehearsal writes when it passes; it must exist")
    parser.add_argument("--keep", action="store_true", help="keep the scratch folder and print where it is")
    args = parser.parse_args(argv)
    nn = args.experiment
    if not jl.NN.match(nn):
        print("The experiment number must be 2 to 4 digits.", file=sys.stderr)
        return 2
    try:
        launch_path, launch = jl.load_launch(nn)
    except jl.Refused as refused:
        print(refused.error, file=sys.stderr)
        return 2
    script = ROOT / launch["script"]
    results = ROOT / launch["results"]
    if not script.is_file():
        print(f"The queue script {launch['script']} does not exist.", file=sys.stderr)
        return 2
    hashes = dict(script=jl.sha256(script), launch=jl.sha256(launch_path))
    root_env = launch.get("rootEnv")
    command = ["bash", str(script), *launch.get("args", [])]
    print(f"Rehearsing experiment {nn}: {launch['script']} {' '.join(launch.get('args', []))}".rstrip(), flush=True)

    scratch = Path(tempfile.mkdtemp(prefix=f"queue_rehearse_{nn}_"))
    (scratch / "bin").mkdir()
    fake = scratch / "bin" / "tsp"
    fake.write_text(f"#!/bin/sh\nexec python3 -I {FAKE} \"$@\"\n")
    fake.chmod(0o755)
    base = {k: v for k, v in os.environ.items() if k not in ("QUEUE_ROOT_OVERRIDE", root_env or "QUEUE_ROOT_OVERRIDE", "FAKE_TSP_DIR",
                                                               "FAKE_TSP_FOREIGN", "FAKE_TSP_START")}
    base["PATH"] = f"{scratch / 'bin'}:{base.get('PATH', '/usr/bin:/bin')}"
    queue_log = ROOT / jl.QUEUE_LOG
    log_before = jl.sha256(queue_log) if queue_log.exists() else None
    results_before = snapshot(results)
    r = Rehearsal()
    plan = None
    try:
        # 0. the GPU rehearsal (a person ran it through the real queue): first, and saying when, because the journal shows
        # only the count of these checks until they are unfolded
        if args.gpu_rehearsal_passed:
            marker = Path(args.gpu_rehearsal_passed)
            marker = marker if marker.is_absolute() else ROOT / marker
            if marker.is_file():
                written = datetime.fromtimestamp(marker.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                r.check(True, f"the GPU rehearsal PASSED: every stage ran on toy sizes in the real queue and wrote its marker "
                              f"{args.gpu_rehearsal_passed} at {written}")
            else:
                r.check(False, f"the GPU rehearsal has NOT passed: its marker {args.gpu_rehearsal_passed} does not exist")
        # 1. the plan
        env = dict(base, FAKE_TSP_DIR=str(scratch / "tsp_dry"))
        rc, out, err = run_script(command + ["--dry-run", "--json"], env, ROOT)
        plans = [l[len("@@plan "):] for l in out.splitlines() if l.startswith("@@plan ")]
        if r.check(rc == 0 and len(plans) == 1, f"`--dry-run --json` exits 0 and prints one @@plan line (exit {rc}, {len(plans)} lines)"):
            try:
                plan = json.loads(plans[0])
            except json.JSONDecodeError as error:
                r.check(False, f"the @@plan line is valid JSON ({error})")
        if plan is not None:
            check_plan(r, plan, launch)
        r.check(not [c for c in calls(scratch / "tsp_dry") if c.get("action") in ("queue", "urgent")], "the dry run queues nothing")
        # 2 and 3. the real script against the fake queue, at the end and at the front
        counts = {}
        for mode, extra in (("end", []), ("next", ["--front"])):
            folder = scratch / f"tsp_{mode}"
            env = dict(base, FAKE_TSP_DIR=str(folder), FAKE_TSP_FOREIGN="2", FAKE_TSP_START="1000",
                       QUEUE_ROOT_OVERRIDE=str(scratch / f"results_{mode}"))
            if root_env:
                env[root_env] = env["QUEUE_ROOT_OVERRIDE"]
            rc, out, err = run_script(command + extra, env, ROOT)
            (scratch / f"{mode}.out").write_text(out); (scratch / f"{mode}.err").write_text(err)
            ids = check_queue(r, mode, rc, out, err, folder, plan or {}, 2)
            counts[mode] = None if ids is None else len(ids)
        r.check(counts["end"] is not None and counts["end"] == counts["next"], f"--front queues the same jobs ({counts['end']} and {counts['next']})")
        r.check(log_before == (jl.sha256(queue_log) if queue_log.exists() else None), f"the real {jl.QUEUE_LOG} was not touched")
        r.check(snapshot(results) == results_before, f"the real results folder {launch['results']} was not touched (QUEUE_ROOT_OVERRIDE"
                                                     f"{' and ' + root_env if root_env else ''} honoured)")
        r.check(hashes == dict(script=jl.sha256(script), launch=jl.sha256(launch_path)), "the script and the launch file did not change during the rehearsal")
    finally:
        if args.keep:
            print(f"Scratch folder kept: {scratch}", flush=True)
        else:
            shutil.rmtree(scratch, ignore_errors=True)
    ok = all(c["ok"] for c in r.checks)
    record = dict(ok=ok, at=jl.now(), experiment=nn, script=launch["script"], launch=str(launch_path.relative_to(ROOT)),
                  sha256=hashes, checks=r.checks, plan=plan)
    results.mkdir(parents=True, exist_ok=True)
    jl.write_atomic(results / "launch_rehearsal.json", record)
    failed = sum(not c["ok"] for c in r.checks)
    print(f"{'PASSED' if ok else 'FAILED'}: {len(r.checks) - failed} of {len(r.checks)} checks passed. Record: {launch['results']}/launch_rehearsal.json", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
