#!/usr/bin/env python3
"""Send a prepared experiment to the GPU queue for the Agentic Journal, once (2026-12-01).

Run through tools/journal_launch.sh, the only command the journal runs on this machine over SSH:

  tools/journal_launch.sh send  <NN> <launchId> <end|next>
  tools/journal_launch.sh check <NN> <launchId>

It prints exactly one line on stdout, `@@launch {json}`; everything else goes to stderr or to
<results>/launch_<launchId>.log. Success: {"ok": true, "experiment", "launchId", "position", "queued": {"first", "last",
"analysis"}, "jobs", "at", "already"}. Failure: {"ok": false, "experiment", "launchId", "error", "retry"}; retry is false
whenever something may have been queued.

`send` refuses unless notes/journal-writeups/<NN>.launch.json and the queue script it names are tracked by git and
unmodified, and <results>/launch_rehearsal.json (tools/queue_rehearse.sh) passed on exactly these two files (their sha256).
It holds a lock on <results>/.launch.lock for the whole send; when <results>/launch_receipt.json exists it prints that
receipt with "already": true and runs nothing (this check comes first, so a send repeated after a dropped connection
always gets its receipt). Otherwise it runs `bash <script> <args...> [--front]` ONCE, in a process of its own session
that does not depend on the SSH connection: it waits up to JOURNAL_LAUNCH_WAIT seconds (100: the journal gives the call 120) for it, and if the wait is
cut short (timeout, dropped connection) the queueing still completes and writes the receipt, which `check` then prints.

The script must print QUEUED_JOBS=<first>-<last> and ANALYSIS_JOB=<id> (and may print QUEUED_COUNT=<n> and JOB=<id> per
job). A success writes launch_receipt.json atomically and adds a line to QUEUE_LOG.txt. A failure where nothing was
queued (no job id printed, no new id in `tsp -l`) is kept in launch_failure.json and may be sent again; a failure where
something may be queued is written as the receipt itself (ok false, retry false), so it is never sent twice.

Environment (tests): JOURNAL_LAUNCH_ROOT (the repository), JOURNAL_LAUNCH_WAIT, JOURNAL_LAUNCH_SCRIPT_TIMEOUT (900).
"""
from __future__ import annotations

import datetime as _dt
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(os.environ.get("JOURNAL_LAUNCH_ROOT") or Path(__file__).resolve().parent.parent).resolve()
WRITEUPS = "notes/journal-writeups"
QUEUE_LOG = "artifacts/so_arm101_v2/bench_pick_replace_v1/QUEUE_LOG.txt"
NN = re.compile(r"^[0-9]{2,3}$")
UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
POSITIONS = ("end", "next")
RESERVED_ARGS = {"--front", "--dry-run", "--json"}
WAIT = float(os.environ.get("JOURNAL_LAUNCH_WAIT", "100"))
SCRIPT_TIMEOUT = float(os.environ.get("JOURNAL_LAUNCH_SCRIPT_TIMEOUT", "900"))
OUT = None   # the real stdout; fd 1 is pointed at stderr so nothing else can reach it


class Refused(Exception):
    def __init__(self, error: str, retry: bool = False):
        super().__init__(error)
        self.error, self.retry = error, retry


def emit(payload: dict) -> None:
    OUT.write("@@launch " + json.dumps(payload, separators=(",", ":")) + "\n")
    OUT.flush()


def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"journal_launch: {message}", file=sys.stderr, flush=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(value, what: str) -> str:
    if not isinstance(value, str) or not value or value.startswith("/") or ".." in Path(value).parts:
        raise Refused(f"The launch file's {what} must be a path inside the repository, got {value!r}.")
    return value


def load_launch(nn: str) -> tuple[Path, dict]:
    path = ROOT / WRITEUPS / f"{nn}.launch.json"
    if not path.is_file():
        raise Refused(f"Experiment {nn} has no launch file ({WRITEUPS}/{nn}.launch.json), so it is not ready to send.")
    try:
        launch = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise Refused(f"{WRITEUPS}/{nn}.launch.json is not valid JSON ({error}).")
    if not isinstance(launch, dict) or str(launch.get("experiment")) != nn:
        raise Refused(f"{WRITEUPS}/{nn}.launch.json is for experiment {launch.get('experiment') if isinstance(launch, dict) else '?'}, not {nn}.")
    relative(launch.get("script"), "script")
    relative(launch.get("results"), "results folder")
    if not str(launch["script"]).endswith(".sh"):
        raise Refused(f"The launch file's script must be a bash queue script (.sh), got {launch['script']!r}.")
    args = launch.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args) or RESERVED_ARGS & set(args):
        raise Refused("The launch file's args must be a list of strings without --front, --dry-run or --json.")
    return path, launch


def git_ok(rel: str) -> bool:
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", "--", rel],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    clean = subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", rel],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    return tracked and clean


def verify(nn: str, launch_path: Path, launch: dict, results: Path) -> None:
    """Everything a send needs besides the lock: committed files and a rehearsal of exactly them."""
    launch_rel = f"{WRITEUPS}/{nn}.launch.json"
    if not git_ok(launch_rel):
        raise Refused(f"{launch_rel} is not committed, or it has changes that are not committed. Commit it, rehearse, and send again.")
    script = ROOT / launch["script"]
    if not script.is_file():
        raise Refused(f"The queue script {launch['script']} does not exist.")
    if not git_ok(launch["script"]):
        raise Refused(f"The queue script {launch['script']} is not committed, or it has changes that are not committed.")
    rehearsal_path = results / "launch_rehearsal.json"
    if not rehearsal_path.is_file():
        raise Refused(f"Experiment {nn} has not been rehearsed: run tools/queue_rehearse.sh {nn} first.")
    try:
        rehearsal = json.loads(rehearsal_path.read_text())
    except json.JSONDecodeError:
        raise Refused(f"The rehearsal record {rehearsal_path.relative_to(ROOT)} is not valid JSON: rehearse again.")
    if rehearsal.get("ok") is not True:
        raise Refused(f"The last rehearsal of experiment {nn} did not pass: fix the script and rehearse again.")
    hashes = rehearsal.get("sha256") or {}
    if hashes.get("script") != sha256(script):
        raise Refused("Rehearse again: the script changed")
    if hashes.get("launch") != sha256(launch_path):
        raise Refused("Rehearse again: the launch file changed")


def take_lock(results: Path, deadline: float) -> int:
    fd = os.open(results / ".launch.lock", os.O_CREAT | os.O_RDWR, 0o644)
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.monotonic() >= deadline:
                os.close(fd)
                raise Refused("Another send of this experiment is still running; check again in a minute.", retry=True)
            time.sleep(0.2)


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def write_atomic(path: Path, payload: dict) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    with os.fdopen(fd, "w") as handle:
        handle.write(json.dumps(payload, indent=1) + "\n")
    os.replace(tmp, path)


def max_tsp_id():
    """The highest job id `tsp -l` lists, or None when it cannot be read. Output goes to a file, not a pipe: a tsp
    server started by this call keeps its inherited descriptors open, and reading a pipe would wait for it."""
    try:
        with tempfile.TemporaryFile() as out:
            rc = subprocess.run(["tsp", "-l"], stdout=out, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, timeout=20).returncode
            out.seek(0)
            text = out.read().decode(errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return None
    if rc != 0:
        return None
    ids = [int(line.split()[0]) for line in text.splitlines() if line.split() and line.split()[0].isdigit()]
    return max(ids, default=0)


def tail(path: Path, lines: int = 6, limit: int = 600) -> str:
    try:
        text = path.read_text(errors="replace").strip().splitlines()[-lines:]
    except OSError:
        return ""
    return " | ".join(t.strip() for t in text if t.strip())[-limit:]


def append_queue_log(line: str) -> None:
    path = ROOT / QUEUE_LOG
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as handle:
            handle.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {line}\n")
    except OSError as error:
        log(f"could not add to {QUEUE_LOG}: {error}")


def run_detached(nn: str, launch_id: str, position: str) -> int:
    """The child, in its own session, holding the lock it inherited: run the queue script once and write the outcome."""
    _, launch = load_launch(nn)
    results = ROOT / launch["results"]
    stem = results / f"launch_{launch_id}"
    command = ["bash", str(ROOT / launch["script"]), *launch.get("args", []), *(["--front"] if position == "next" else [])]
    env = {k: v for k, v in os.environ.items() if k not in ("QUEUE_ROOT_OVERRIDE", launch.get("rootEnv") or "QUEUE_ROOT_OVERRIDE",
                                                            "JOURNAL_LAUNCH_LOCK_FD")}
    before = max_tsp_id()
    log(f"{now()} experiment {nn}, launch {launch_id}, position {position}: {' '.join(command)} (tsp -l highest id before: {before})")
    rc, timed_out = None, False
    with open(f"{stem}.out", "w") as out, open(f"{stem}.err", "w") as err:
        try:
            rc = subprocess.run(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                timeout=SCRIPT_TIMEOUT, start_new_session=True).returncode
        except subprocess.TimeoutExpired:
            timed_out = True
    after = max_tsp_id()
    text = Path(f"{stem}.out").read_text(errors="replace")
    log(f"{now()} the script exited {rc}{' (timed out)' if timed_out else ''}; tsp -l highest id after: {after}\n--- its stdout:\n{text}")
    queued = re.findall(r"^QUEUED_JOBS=(\d+)-(\d+)\s*$", text, re.M)
    analysis = re.findall(r"^ANALYSIS_JOB=(\d+)\s*$", text, re.M)
    count = re.findall(r"^QUEUED_COUNT=(\d+)\s*$", text, re.M)
    each = re.findall(r"^JOB=(\d+)\s*$", text, re.M)
    base = dict(experiment=nn, launchId=launch_id)
    if rc == 0 and queued and analysis:
        first, last = int(queued[-1][0]), int(queued[-1][1])
        receipt = dict(ok=True, **base, position=position, queued=dict(first=first, last=last, analysis=int(analysis[-1])),
                       jobs=int(count[-1]) if count else last - first + 1, at=now(), already=False)
        write_atomic(results / "launch_receipt.json", receipt)
        (results / "launch_failure.json").unlink(missing_ok=True)
        append_queue_log(f"Experiment {nn} sent from the journal (launch {launch_id}, position {position}): "
                         f"{launch['script']} queued jobs {first}-{last} ({receipt['jobs']}), analysis {receipt['queued']['analysis']}")
        return 0
    why = (f"The queue script ran for more than {SCRIPT_TIMEOUT:.0f} s and was stopped" if timed_out else
           f"The queue script exited {rc}" if rc != 0 else "The queue script did not print QUEUED_JOBS= and ANALYSIS_JOB=")
    seen = sorted({int(x) for pair in queued for x in pair} | {int(x) for x in analysis + each})
    new_in_queue = before is not None and after is not None and after > before
    maybe_queued = bool(seen) or new_in_queue or before is None or after is None
    error = why + "."
    last_lines = tail(Path(f"{stem}.err"))
    if last_lines:
        error += f" Its last error lines: {last_lines}"
    if maybe_queued:
        detail = []
        if seen:
            detail.append(f"it printed job ids {', '.join(map(str, seen))}")
        if new_in_queue:
            detail.append(f"tsp -l went from id {before} to {after}")
        if before is None or after is None:
            detail.append("tsp -l could not be read to rule it out")
        error += f" Something may already be queued ({'; '.join(detail)}): look at tsp -l on the PC before sending it again."
    failure = dict(ok=False, **base, error=error, retry=not maybe_queued, at=now())
    if maybe_queued:   # never sent twice: this is the receipt now
        failure["already"] = False
        write_atomic(results / "launch_receipt.json", failure)
        append_queue_log(f"Experiment {nn} sent from the journal (launch {launch_id}, position {position}) FAILED and may be partly queued: {error}")
    else:
        write_atomic(results / "launch_failure.json", failure)
    return 1


def finish(nn: str, launch_id: str, results: Path) -> int:
    receipt = read_json(results / "launch_receipt.json")
    if isinstance(receipt, dict) and receipt.get("launchId") == launch_id:
        emit(receipt)
        return 0 if receipt.get("ok") else 1
    failure = read_json(results / "launch_failure.json")
    if isinstance(failure, dict) and failure.get("launchId") == launch_id:
        emit(failure)
        return 1
    emit(dict(ok=False, experiment=nn, launchId=launch_id, retry=False,
              error=f"The send ended without a receipt; something may be queued. Read {results.relative_to(ROOT)}/launch_{launch_id}.log and tsp -l on the PC."))
    return 1


def send(nn: str, launch_id: str, position: str) -> int:
    launch_path, launch = load_launch(nn)
    results = ROOT / launch["results"]
    results.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    lock = take_lock(results, started + WAIT)
    try:
        receipt = read_json(results / "launch_receipt.json")
        if isinstance(receipt, dict):
            emit({**receipt, "already": True})
            return 0
        verify(nn, launch_path, launch, results)
        child_log = open(results / f"launch_{launch_id}.log", "a")
        child = subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()), "_run", nn, launch_id, position],
                                 env={**os.environ, "JOURNAL_LAUNCH_ROOT": str(ROOT)}, cwd=ROOT, stdin=subprocess.DEVNULL,
                                 stdout=child_log, stderr=child_log, pass_fds=(lock,), start_new_session=True)
        child_log.close()
    finally:
        os.close(lock)   # the child holds the same lock (same open file) until it is done
    try:
        child.wait(timeout=max(1.0, WAIT - (time.monotonic() - started)))
    except subprocess.TimeoutExpired:
        emit(dict(ok=False, experiment=nn, launchId=launch_id, retry=True,
                  error=f"The queue script is still running after {WAIT:.0f} s. It will finish on its own and write its receipt; check again in a minute."))
        return 1
    return finish(nn, launch_id, results)


def check(nn: str, launch_id: str) -> int:
    _, launch = load_launch(nn)
    results = ROOT / launch["results"]
    receipt = read_json(results / "launch_receipt.json")
    if isinstance(receipt, dict):
        emit({**receipt, "already": True})
        return 0
    failure = read_json(results / "launch_failure.json")
    if isinstance(failure, dict) and failure.get("launchId") == launch_id:
        emit(failure)
        return 1
    busy = False
    if (results / ".launch.lock").exists():
        fd = os.open(results / ".launch.lock", os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            busy = True
        finally:
            os.close(fd)
    emit(dict(ok=False, experiment=nn, launchId=launch_id, error="no receipt", retry=True, **({"inProgress": True} if busy else {})))
    return 1


def main(argv: list[str]) -> int:
    global OUT
    OUT = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    command = argv[0] if argv else ""
    nn = argv[1] if len(argv) > 1 else ""
    launch_id = argv[2] if len(argv) > 2 else ""
    try:
        if command == "_run":
            return run_detached(nn, launch_id, argv[3])
        if command not in ("send", "check") or len(argv) != (4 if command == "send" else 3):
            raise Refused("Usage: tools/journal_launch.sh send <NN> <launchId> <end|next> | check <NN> <launchId>")
        if not NN.match(nn):
            raise Refused(f"The experiment number must be 2 or 3 digits, got {nn!r}.")
        if not UUID.match(launch_id):
            raise Refused(f"The launch id must be a UUID, got {launch_id!r}.")
        if command == "check":
            return check(nn, launch_id)
        if argv[3] not in POSITIONS:
            raise Refused(f"The position must be 'end' or 'next', got {argv[3]!r}.")
        return send(nn, launch_id, argv[3])
    except Refused as refused:
        if command == "_run":
            raise
        emit(dict(ok=False, experiment=nn, launchId=launch_id, error=refused.error, retry=refused.retry))
        return 1
    except Exception as error:   # the journal always gets its one line
        if command == "_run":
            raise
        emit(dict(ok=False, experiment=nn, launchId=launch_id, retry=False,
                  error=f"journal_launch failed unexpectedly ({type(error).__name__}: {error}); look at tsp -l and the results folder on the PC."))
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
