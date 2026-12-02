"""Sending a prepared experiment from the journal (tools/journal_launch.sh, tools/queue_rehearse.sh), its live charts
(tools/journal_metrics.py) and the plan upload (tools/journal_writeup.py launch), on scratch git repositories with the
fake task spooler (tools/fake_tsp.py) first on PATH. CPU only; nothing reaches the real queue (2026-12-01)."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import journal_writeup  # noqa: E402

NN = "999"
SCRIPT = "simulation_code/queue_launch_selftest.sh"
RESULTS = "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/launch_selftest"
LAUNCH_ID = "123e4567-e89b-12d3-a456-426614174000"
OTHER_ID = "9b2f6c1e-0d4a-4c3b-8e7f-1a2b3c4d5e6f"
CHART = {"key": "loss", "title": "Training loss", "caption": "Loss of every run.", "metrics": ["03_training/loss"],
         "x": "03_training/step", "runs": "", "lineBy": "run", "log": True, "good": "down", "marks": [{"y": 1e-3, "label": "target"}]}
LAUNCH = {"experiment": NN, "project": "SO-ARM-101", "machine": "win11", "script": SCRIPT, "args": [], "results": RESULTS,
          "wandb": {"entity": "someone", "project": "so-arm101-v2-scaling", "group": "launch-selftest"}, "charts": [CHART]}


def git(root: Path, *args):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
                   check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    """A scratch repository with the self-test queue script and its launch file committed, and a fake tsp on PATH."""
    root = tmp_path / "repo"
    (root / "simulation_code").mkdir(parents=True)
    (root / "notes" / "journal-writeups").mkdir(parents=True)
    shutil.copy(REPO / SCRIPT, root / SCRIPT)
    (root / "notes" / "journal-writeups" / f"{NN}.launch.json").write_text(json.dumps(LAUNCH, indent=1) + "\n")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "init")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "tsp").write_text(f"#!/bin/sh\nexec python3 -I {REPO / 'tools' / 'fake_tsp.py'} \"$@\"\n")
    (bin_dir / "tsp").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("QUEUE_ROOT_OVERRIDE", "SELFTEST_", "FAKE_TSP_", "JOURNAL_LAUNCH_"))}
    env.update(PATH=f"{bin_dir}:{env['PATH']}", JOURNAL_LAUNCH_ROOT=str(root), FAKE_TSP_DIR=str(tmp_path / "queue"),
               FAKE_TSP_START="460", FAKE_TSP_FOREIGN="2")
    assert shutil.which("tsp", path=env["PATH"]) == str(bin_dir / "tsp")      # never the real task spooler
    return root, env


def rehearse(root: Path, env: dict, *extra) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(REPO / "tools" / "queue_rehearse.sh"), NN, *extra], env=env, capture_output=True, text=True, timeout=120)


def launch(env: dict, *args, **more) -> tuple[int, dict]:
    done = subprocess.run(["bash", str(REPO / "tools" / "journal_launch.sh"), *args], env=dict(env, **more), capture_output=True, text=True, timeout=120)
    lines = done.stdout.splitlines()
    assert len(lines) == 1 and lines[0].startswith("@@launch "), (done.stdout, done.stderr)
    return done.returncode, json.loads(lines[0][len("@@launch "):])


def queued_calls(env: dict) -> list[dict]:
    path = Path(env["FAKE_TSP_DIR"]) / "calls.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [r for r in rows if r.get("action") in ("queue", "urgent")]


def queue_order(env: dict) -> list[int]:
    return json.loads((Path(env["FAKE_TSP_DIR"]) / "state.json").read_text())["queue"]


def rehearsed(repo):
    root, env = repo
    done = rehearse(root, env)
    assert done.returncode == 0, done.stdout + done.stderr
    record = json.loads((root / RESULTS / "launch_rehearsal.json").read_text())
    assert record["ok"] and all(c["ok"] for c in record["checks"]) and record["plan"]["jobs"] == 3
    return root, env


def test_rehearsal_passes_and_records_hashes_and_the_plan(repo):
    root, env = rehearsed(repo)
    record = json.loads((root / RESULTS / "launch_rehearsal.json").read_text())
    import hashlib
    assert record["sha256"] == {"script": hashlib.sha256((root / SCRIPT).read_bytes()).hexdigest(),
                                "launch": hashlib.sha256((root / "notes/journal-writeups/999.launch.json").read_bytes()).hexdigest()}
    assert record["plan"]["run_names"] == ["toy_a", "toy_b", "toy_c"] and record["plan"]["stages"][0]["jobs"] == 3
    texts = " | ".join(c["text"] for c in record["checks"])
    assert "[next] with --front" in texts and "every -D names a job" in texts and "QUEUE_LOG.txt was not touched" in texts
    assert not (root / "artifacts/so_arm101_v2/bench_pick_replace_v1/QUEUE_LOG.txt").exists()   # the scratch folder took it
    assert not queued_calls(env)                                                                  # its own fake, not this one
    # the GPU rehearsal's marker: a missing one fails the rehearsal
    done = rehearse(root, env, "--gpu-rehearsal-passed", str(root / "gpu_ok"))
    assert done.returncode == 1 and not json.loads((root / RESULTS / "launch_rehearsal.json").read_text())["ok"]
    (root / "gpu_ok").write_text("ok")
    assert rehearse(root, env, "--gpu-rehearsal-passed", str(root / "gpu_ok")).returncode == 0


def test_a_script_that_breaks_the_rules_fails_its_rehearsal(repo):
    root, env = repo
    script = (root / SCRIPT).read_text()
    # the analysis job made to depend on the job before it, and no --front handling
    broken = script.replace('ANALYSIS=$(tsp -L analysis bash', 'ANALYSIS=$(tsp -L analysis -D "$PREV" bash').replace('if [ $FRONT = 1 ]; then', 'if false; then')
    assert broken != script
    (root / SCRIPT).write_text(broken)
    done = rehearse(root, env)
    record = json.loads((root / RESULTS / "launch_rehearsal.json").read_text())
    failed = [c["text"] for c in record["checks"] if not c["ok"]]
    assert done.returncode == 1 and not record["ok"]
    assert any("the last job is the analysis job" in t for t in failed) and any("[next] with --front" in t for t in failed)


def test_send_queues_once_and_a_second_send_returns_the_same_receipt(repo):
    root, env = rehearsed(repo)
    rc, receipt = launch(env, "send", NN, LAUNCH_ID, "end")
    assert rc == 0 and receipt["ok"] and receipt["already"] is False and receipt["experiment"] == NN and receipt["launchId"] == LAUNCH_ID
    assert receipt["position"] == "end" and receipt["queued"] == {"first": 462, "last": 464, "analysis": 465} and receipt["jobs"] == 3
    assert datetime.fromisoformat(receipt["at"]).tzinfo is not None
    calls = queued_calls(env)
    assert [c["id"] for c in calls] == [462, 463, 464, 465] and queue_order(env) == [460, 461, 462, 463, 464, 465]
    log = (root / "artifacts/so_arm101_v2/bench_pick_replace_v1/QUEUE_LOG.txt").read_text()
    assert f"Experiment {NN} sent from the journal (launch {LAUNCH_ID}, position end)" in log and "462-464" in log
    stored = json.loads((root / RESULTS / "launch_receipt.json").read_text())
    assert stored == receipt
    rc, again = launch(env, "send", NN, OTHER_ID, "next")
    assert rc == 0 and again == dict(receipt, already=True) and queued_calls(env) == calls
    rc, checked = launch(env, "check", NN, LAUNCH_ID)
    assert rc == 0 and checked == dict(receipt, already=True)


def test_send_next_puts_the_experiment_first(repo):
    root, env = rehearsed(repo)
    rc, receipt = launch(env, "send", NN, LAUNCH_ID, "next")
    assert rc == 0 and receipt["position"] == "next"
    assert queue_order(env) == [462, 463, 464, 465, 460, 461]


def test_check_without_a_receipt(repo):
    root, env = rehearsed(repo)
    rc, payload = launch(env, "check", NN, LAUNCH_ID)
    assert rc == 1 and payload["ok"] is False and payload["error"] == "no receipt" and payload["retry"] is True


@pytest.mark.parametrize("change", ["modified", "staged", "untracked"])
def test_an_uncommitted_or_modified_launch_file_is_refused(repo, change):
    root, env = rehearsed(repo)
    path = root / "notes/journal-writeups/999.launch.json"
    if change == "untracked":
        git(root, "rm", "-q", "--cached", str(path))
        git(root, "commit", "-qm", "untrack")
    else:
        path.write_text(path.read_text() + " \n")
        if change == "staged":
            git(root, "add", str(path))
    rc, payload = launch(env, "send", NN, LAUNCH_ID, "end")
    assert rc == 1 and payload["ok"] is False and payload["retry"] is False and "not committed" in payload["error"]
    assert not queued_calls(env) and not (root / RESULTS / "launch_receipt.json").exists()


def test_a_modified_script_is_refused(repo):
    root, env = rehearsed(repo)
    (root / SCRIPT).write_text((root / SCRIPT).read_text() + "\n# changed\n")
    rc, payload = launch(env, "send", NN, LAUNCH_ID, "end")
    assert rc == 1 and "queue script" in payload["error"] and "not committed" in payload["error"] and not queued_calls(env)


def test_a_missing_or_stale_rehearsal_is_refused(repo):
    root, env = repo
    rc, payload = launch(env, "send", NN, LAUNCH_ID, "end")
    assert rc == 1 and "not been rehearsed" in payload["error"] and payload["retry"] is False
    rehearsed(repo)
    (root / SCRIPT).write_text((root / SCRIPT).read_text() + "\n# changed after the rehearsal, and committed\n")
    git(root, "commit", "-qam", "change the script")
    rc, payload = launch(env, "send", NN, LAUNCH_ID, "end")
    assert rc == 1 and payload["error"] == "Rehearse again: the script changed" and payload["retry"] is False
    record = root / RESULTS / "launch_rehearsal.json"
    assert rehearse(root, env).returncode == 0
    data = json.loads(record.read_text()); data["ok"] = False; record.write_text(json.dumps(data))
    rc, payload = launch(env, "send", NN, LAUNCH_ID, "end")
    assert rc == 1 and "did not pass" in payload["error"]
    assert not queued_calls(env)


def test_a_script_that_fails_before_queueing_can_be_sent_again(repo):
    root, env = rehearsed(repo)
    rc, payload = launch(env, "send", NN, LAUNCH_ID, "end", SELFTEST_EXIT="2")
    assert rc == 1 and payload["ok"] is False and payload["retry"] is True
    assert "exited 2" in payload["error"] and "exiting 2 before queueing" in payload["error"]
    assert not (root / RESULTS / "launch_receipt.json").exists() and not queued_calls(env)
    rc, checked = launch(env, "check", NN, LAUNCH_ID)
    assert checked["ok"] is False and checked["error"] == payload["error"]
    rc, receipt = launch(env, "send", NN, OTHER_ID, "end")
    assert rc == 0 and receipt["ok"] and receipt["launchId"] == OTHER_ID and not (root / RESULTS / "launch_failure.json").exists()


def test_a_script_that_fails_after_queueing_is_never_sent_twice(repo):
    root, env = rehearsed(repo)
    rc, payload = launch(env, "send", NN, LAUNCH_ID, "end", SELFTEST_FAIL_AFTER="1")
    assert rc == 1 and payload["ok"] is False and payload["retry"] is False
    assert "exited 3" in payload["error"] and "may already be queued" in payload["error"] and "462" in payload["error"]
    calls = queued_calls(env)
    assert len(calls) == 1
    rc, again = launch(env, "send", NN, OTHER_ID, "end")
    assert again == dict(payload, already=True) and queued_calls(env) == calls
    assert "FAILED and may be partly queued" in (root / "artifacts/so_arm101_v2/bench_pick_replace_v1/QUEUE_LOG.txt").read_text()


@pytest.mark.parametrize("args, words", [
    (["send", "7", LAUNCH_ID, "end"], "2 or 3 digits"),
    (["send", "1000", LAUNCH_ID, "end"], "2 or 3 digits"),
    (["send", "99;rm", LAUNCH_ID, "end"], "2 or 3 digits"),
    (["send", NN, "not-a-uuid", "end"], "UUID"),
    (["send", NN, LAUNCH_ID, "front"], "'end' or 'next'"),
    (["send", NN, LAUNCH_ID], "Usage"),
    (["check", NN, "x"], "UUID"),
    (["queue", NN, LAUNCH_ID, "end"], "Usage"),
    ([], "Usage"),
])
def test_bad_arguments_are_refused_with_one_line(repo, args, words):
    root, env = rehearsed(repo)
    rc, payload = launch(env, *args)
    assert rc == 1 and payload["ok"] is False and words in payload["error"] and not queued_calls(env)


def test_the_queueing_finishes_when_the_wait_is_cut_short(repo):
    root, env = rehearsed(repo)
    rc, payload = launch(env, "send", NN, LAUNCH_ID, "end", SELFTEST_SLEEP="3", JOURNAL_LAUNCH_WAIT="1")
    assert rc == 1 and payload["ok"] is False and payload["retry"] is True and "still running" in payload["error"]
    rc, checked = launch(env, "check", NN, LAUNCH_ID)
    assert checked["error"] == "no receipt" and checked.get("inProgress") is True
    # a second send meanwhile waits for the lock and then returns the first one's receipt
    rc, second = launch(env, "send", NN, OTHER_ID, "end")
    assert rc == 0 and second["ok"] and second["launchId"] == LAUNCH_ID and second["already"] is True
    assert len(queued_calls(env)) == 4


def test_a_dropped_connection_does_not_stop_the_queueing(repo):
    root, env = rehearsed(repo)
    sender = subprocess.Popen(["bash", str(REPO / "tools" / "journal_launch.sh"), "send", NN, LAUNCH_ID, "end"], env=dict(env, SELFTEST_SLEEP="2"),
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True)
    time.sleep(1.0)
    os.killpg(sender.pid, signal.SIGHUP)              # what sshd does to the session when the connection drops
    sender.wait(timeout=10)
    deadline = time.time() + 20
    while time.time() < deadline and not (root / RESULTS / "launch_receipt.json").exists():
        time.sleep(0.2)
    rc, checked = launch(env, "check", NN, LAUNCH_ID)
    assert rc == 0 and checked["ok"] and checked["already"] is True and checked["queued"]["analysis"] == 465


# ---- journal_metrics.py


def metrics(env: dict, request) -> dict:
    text = request if isinstance(request, str) else json.dumps(request)
    done = subprocess.run([sys.executable, "-I", str(REPO / "tools" / "journal_metrics.py"), NN], input=text, env=env,
                          capture_output=True, text=True, timeout=60)
    lines = done.stdout.splitlines()
    assert len(lines) == 1 and lines[0].startswith("@@metrics "), (done.stdout, done.stderr)
    return json.loads(lines[0][len("@@metrics "):])


TRAIN_LOG = """VLA speed switches: channels-last compile fused-adamw
wandb: Syncing run abr-x
VLA step 200/1000 loss 1.6486 grad 37.881 563.2 samples/s wait 0% eta 2.5 h
VLA step 400/1000 loss 0.6280 grad 35.034 875.6 samples/s wait 4% eta 1.6 h
VLA eval step 400: heldout90 2.11e-03 train90 2.43e-03 ratio 0.9x median 2.0e-03 under2.5e-4 0/10
VLA step 600/1000 loss 0.2671 grad 27.390 858.1 samples/s wait 0% eta 1.6 h
VLA step 800/1000 loss 0.2000 grad 27.390 858.1 samples/s wait 0% eta 1.6 h
Traceback (most recent call last):
RuntimeError: CUDA error: unknown error
VLA resumed at step 400
VLA step 600/1000 loss 0.3000 grad 20.000 860.0 samples/s wait 0% eta 1.5 h
"""


def build_runs(root: Path, many: int = 0):
    runs = root / RESULTS / "runs"
    a = runs / "a_jsonl"
    a.mkdir(parents=True)
    with open(a / "metrics.jsonl", "w") as f:
        for i in range(1000):
            step = 20 * i
            row = {"step": step, "03_training/step": step, "03_training/loss": 1.0 / (i + 1), "04_throughput/samples_per_s": 900.0}
            if i % 50 == 0:
                row.update({"02_generalisation/heldout_start_90": 0.1 / (i + 1), "02_generalisation/pose/pose_000": 0.5, "02_generalisation/pose/pose_001": 0.25})
            f.write(json.dumps(row) + "\n")
        f.write('{"step": 20000, "03_training/lo')                     # a line being written
    (a / "progress.json").write_text(json.dumps(dict(status="running", step=19980, steps_target=40000, updated_at=1796000000.5,
                                                     wandb_url="https://wandb.ai/x/y/runs/aaa")))
    b = runs / "b_fallback"
    b.mkdir()
    (b / "train.log").write_text(TRAIN_LOG)
    (b / "heldout_curve.jsonl").write_text("".join(json.dumps(dict(step=s, heldout_start_90=v, per_pose=dict(pose_000=v * 2), median=v)) + "\n"
                                                   for s, v in ((0, 0.24), (400, 2e-3), (800, 1e-3))))
    (b / "progress.json").write_text(json.dumps(dict(status="complete", step=1000, steps_target=1000)))
    (b / "result.json").write_text("{}")
    (b / "wandb.json").write_text(json.dumps(dict(id="bbb", url="https://wandb.ai/x/y/runs/bbb")))
    c = runs / "c_failed"
    c.mkdir()
    (c / "progress.json").write_text(json.dumps(dict(status="failed", step=300, steps_target=1000)))
    (runs / "d_empty").mkdir()
    for i in range(many):
        extra = runs / f"z{i:02d}"
        extra.mkdir()
        (extra / "metrics.jsonl").write_text("".join(json.dumps({"step": s, "03_training/loss": 1.0}) + "\n" for s in range(300)))
    (root / RESULTS / "launch_rehearsal.json").write_text(json.dumps(dict(ok=True, plan=dict(run_names=["a_jsonl", "b_fallback", "e_not_started"]))))


def tree(root: Path) -> dict:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*")}


def test_metrics_from_metrics_jsonl_and_the_fallbacks(repo):
    root, env = repo
    build_runs(root)
    before = tree(root)
    d = metrics(env, {"metrics": ["03_training/loss", "02_generalisation/heldout_start_90", "04_throughput/samples_per_s"], "maxPoints": 50})
    assert tree(root) == before                                     # nothing written
    assert d["ok"] and d["experiment"] == NN and abs(d["readAt"] - time.time()) < 60
    runs = {r["name"]: r for r in d["runs"]}
    assert runs["a_jsonl"] == dict(name="a_jsonl", state="running", step=19980, steps=40000, wandbUrl="https://wandb.ai/x/y/runs/aaa",
                                   updatedAt=runs["a_jsonl"]["updatedAt"]) and runs["a_jsonl"]["updatedAt"] >= 1796000000
    assert runs["b_fallback"]["state"] == "finished" and runs["b_fallback"]["wandbUrl"] == "https://wandb.ai/x/y/runs/bbb"
    assert runs["c_failed"]["state"] == "failed" and runs["d_empty"]["state"] == "waiting" and runs["e_not_started"]["state"] == "waiting"
    series = {(s["run"], s["metric"]): s["points"] for s in d["series"]}
    loss = series[("a_jsonl", "03_training/loss")]
    assert len(loss) == 50                                          # 1000 points in 50 buckets of 20, by their means
    assert loss[0][0] == round(sum(20 * i for i in range(20)) / 20) and loss[0][1] == pytest.approx(sum(1 / (i + 1) for i in range(20)) / 20, rel=1e-5)
    assert len(series[("a_jsonl", "02_generalisation/heldout_start_90")]) == 20
    # the train.log fallback: the attempt resumed at step 400 replaces the first attempt's steps 600 and 800
    assert series[("b_fallback", "03_training/loss")] == [[200, 1.6486], [400, 0.628], [600, 0.3]]
    assert series[("b_fallback", "04_throughput/samples_per_s")][-1] == [600, 860.0]
    assert series[("b_fallback", "02_generalisation/heldout_start_90")] == [[0, 0.24], [400, 0.002], [800, 0.001]]
    assert not any(run == "c_failed" for run, _ in series)


def test_metrics_wildcard_empty_request_and_the_cap(repo):
    root, env = repo
    build_runs(root, many=11)
    d = metrics(env, {"metrics": ["02_generalisation/pose/*"]})
    names = sorted({(s["run"], s["metric"]) for s in d["series"]})
    assert names == [("a_jsonl", "02_generalisation/pose/pose_000"), ("a_jsonl", "02_generalisation/pose/pose_001"),
                     ("b_fallback", "02_generalisation/pose/pose_000")]
    d = metrics(env, "")                                            # empty stdin: the launch file's charts
    assert {s["metric"] for s in d["series"]} == {"03_training/loss"}
    assert len(d["runs"]) == 16                                     # more than 12 runs: at most 120 points
    assert max(len(s["points"]) for s in d["series"]) == 120
    d = metrics(env, {"metrics": ["03_training/*s"], "maxPoints": 1000})
    assert {s["metric"] for s in d["series"]} == {"03_training/loss"} and max(len(s["points"]) for s in d["series"]) == 120


def test_metrics_errors_are_one_line(repo):
    root, env = repo
    assert metrics(env, {"metrics": ["a*b*c"]})["ok"] is False
    assert metrics(env, "not json")["ok"] is False
    assert metrics(env, {"metrics": ["03_training/loss"], "maxPoints": 1})["ok"] is False
    done = subprocess.run([sys.executable, "-I", str(REPO / "tools" / "journal_metrics.py"), "12"], input="", env=env, capture_output=True, text=True)
    payload = json.loads(done.stdout.removeprefix("@@metrics "))
    assert done.returncode == 1 and set(payload) == {"ok", "error"} and payload["ok"] is False and "no readable launch file" in payload["error"]


def test_metrics_is_fast_on_sixty_runs(repo):
    root, env = repo
    runs = root / RESULTS / "runs"
    line = {"02_generalisation/pose/pose_%03d" % i: 0.1 for i in range(10)}
    for r in range(60):
        folder = runs / f"r{r:02d}"
        folder.mkdir(parents=True)
        with open(folder / "metrics.jsonl", "w") as f:
            for i in range(2000):
                row = {"step": 20 * i, "03_training/step": 20 * i, "03_training/loss": 0.1, "03_training/grad_norm": 1.0,
                       "04_throughput/samples_per_s": 900.0, "04_throughput/eta_hours": 1.0}
                if i % 125 == 0:
                    row.update({"02_generalisation/heldout_start_90": 1e-3, **line})
                f.write(json.dumps(row) + "\n")
        (folder / "progress.json").write_text(json.dumps(dict(status="running", step=40000, steps_target=40000)))
    started = time.perf_counter()
    d = metrics(env, {"metrics": ["02_generalisation/heldout_start_90", "03_training/loss"]})
    took = time.perf_counter() - started
    assert d["ok"] and len(d["runs"]) == 60 and len(d["series"]) == 120
    assert took < 4.0, took                                          # the contract asks for 2 s; the margin is for a busy machine


def keys(env: dict, *args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", str(REPO / "tools" / "journal_metrics.py"), NN, "--keys", *args], env=env,
                          capture_output=True, text=True, timeout=60)


CHARTS_FILE = {"experiment": NN, "results": RESULTS, "wandb": {"entity": "someone", "project": "so-arm101-v2-scaling", "group": ""},
               "charts": [dict(CHART, caption="Loss of every run. " * 10)]}


def test_metrics_from_a_charts_file_without_a_launch_file(repo):
    root, env = repo
    build_runs(root)
    (root / "notes/journal-writeups" / f"{NN}.launch.json").unlink()
    grad = dict(CHART, key="grad", metrics=["03_training/grad_norm"], marks=[])
    (root / "notes/journal-writeups" / f"{NN}.charts.json").write_text(json.dumps(dict(CHARTS_FILE, charts=[grad])))
    d = metrics(env, "")                                            # empty stdin: the charts file's charts
    assert d["ok"] and {s["metric"] for s in d["series"]} == {"03_training/grad_norm"}
    assert {s["run"] for s in d["series"]} == {"b_fallback"}       # from train.log; a_jsonl never logged it
    (root / "notes/journal-writeups" / f"{NN}.charts.json").write_text("{not json")
    d = metrics(env, "")
    assert d["ok"] is False and f"{NN}.charts.json" in d["error"] and f"{NN}.launch.json" in d["error"]


def test_runs_are_found_without_a_runs_folder(repo):
    root, env = repo
    base = root / RESULTS
    def run(rel, name, text):
        (base / rel).mkdir(parents=True, exist_ok=True)
        (base / rel / name).write_text(text)
    line = lambda step, loss: json.dumps({"step": step, "03_training/step": step, "03_training/loss": loss}) + "\n"
    run("test_s202", "metrics.jsonl", line(20, 1.0) + line(40, 0.5))
    run("test_s202/evaluations/exec30", "progress.json", json.dumps(dict(status="running", step=1)))   # inside a run: not a run
    run("arms/control_s202", "heldout_curve.jsonl", json.dumps(dict(step=0, heldout_start_90=0.2)) + "\n")
    run("x/same", "train.log", "PI05 step 100/200 loss 0.5000 grad 1.500 10.0 samples/s wait 3% eta 0.1 h\n")
    run("y/same", "progress.json", json.dumps(dict(status="running", phase="load", steps_target=200)))
    run("rehearsal/train", "metrics.jsonl", line(20, 9.0))                               # the rehearsal: never a run
    run("rehearsal_2/train", "metrics.jsonl", line(20, 9.0))
    run("cap2400_s30", "progress.json", json.dumps(dict(status="complete", episodes=2400)))   # a capture job
    run("stats", "progress.json", json.dumps(dict(status="complete", model="act", steps_target=30000)))   # a statistics job
    run("evals/cell", "metrics.jsonl", line(20, 9.0))
    run("a/b/c/deep", "metrics.jsonl", line(20, 9.0))                                    # deeper than 3 levels
    d = metrics(env, {"metrics": ["03_training/loss", "03_training/flow_loss", "02_generalisation/heldout_start_90"]})
    assert d["ok"]
    assert sorted(r["name"] for r in d["runs"]) == ["control_s202", "test_s202", "x/same", "y/same"]
    series = {(s["run"], s["metric"]): s["points"] for s in d["series"]}
    assert series == {("test_s202", "03_training/loss"): [[20, 1.0], [40, 0.5]], ("control_s202", "02_generalisation/heldout_start_90"): [[0, 0.2]],
                      ("x/same", "03_training/flow_loss"): [[100, 0.5]]}
    assert {r["name"]: r["state"] for r in d["runs"]}["y/same"] == "running"


def test_keys_lists_every_metric_and_the_runs(repo):
    root, env = repo
    build_runs(root)
    before = tree(root)
    done = keys(env)
    assert done.returncode == 0, done.stderr
    assert tree(root) == before                                     # nothing written
    text = done.stdout
    assert text.splitlines()[0].startswith(f"Metrics logged by the runs of experiment {NN}: 4 runs")
    loss = next(l for l in text.splitlines() if l.startswith("03_training/loss "))
    assert "2 runs" in loss and "1003 points" in loss and "steps 0..19980" in loss and "1 -> 0.001 (a_jsonl)" in loss
    assert any(l.startswith("03_training/grad_norm ") and l.endswith("(log)") for l in text.splitlines())
    assert "02_generalisation/pose/pose_001 " in text
    assert ["a_jsonl", "running", "step", "19980/40000", "https://wandb.ai/x/y/runs/aaa"] in [l.split() for l in text.splitlines()]
    assert "c_failed" in text and "d_empty" in text
    # the rehearsal's runs, before the real ones exist
    toy = root / RESULTS / "rehearsal" / "runs" / "toy"
    toy.mkdir(parents=True)
    (toy / "metrics.jsonl").write_text(json.dumps({"step": 10, "03_training/step": 10, "01_outcome/successes_exec30": 0}) + "\n")
    done = keys(env, "--rehearsal")
    assert done.returncode == 0 and done.stdout.startswith("REHEARSAL") and "01_outcome/successes_exec30" in done.stdout and "\ntoy " in done.stdout
    assert "a_jsonl" not in done.stdout
    # no charts or launch file: --results names the folder
    (root / "notes/journal-writeups" / f"{NN}.launch.json").unlink()
    assert keys(env).returncode == 1
    done = keys(env, "--results", RESULTS)
    assert done.returncode == 0 and "b_fallback" in done.stdout
    assert keys(env, "--results", "/etc").returncode == 1


# ---- journal_writeup.py launch


def test_launch_file_problems():
    assert journal_writeup.launch_problems(NN, LAUNCH) == []
    bad = dict(LAUNCH, experiment="75", args=["--front"], extra=1, charts=[dict(CHART, lineBy="seed", caption="x" * 201, good="sideways",
                                                                                  metrics=["loss"], marks=[{"y": 0, "label": "zero"}])] * 7)
    found = " | ".join(journal_writeup.launch_problems(NN, bad))
    for words in ("unknown field 'extra'", "experiment is '75'", "args:", "7 charts, the limit is 6", "lineBy", "caption", "good",
                  "numbered W&B key", "marks[0]", "must be non-empty and unique"):
        assert words in found, words


def test_launch_builds_the_plan_and_puts_it(repo, monkeypatch, capsys):
    root, env = rehearsed(repo)
    monkeypatch.setattr(journal_writeup, "ROOT", root)
    sent = []
    monkeypatch.setattr(journal_writeup, "call", lambda method, path, body=None: sent.append((method, path, body)) or {"success": True, "data": {"ready": True}})
    journal_writeup.main(["launch", NN])
    method, path, body = sent[0]
    assert method == "PUT" and path == "/api/experiments/launch" and body["id"] == NN
    plan = body["plan"]
    import hashlib
    assert plan["command"] == f"bash {SCRIPT}" and plan["jobs"] == 3 and plan["gpuHours"] == 0.03 and plan["stages"] == [{"name": "toy trainings", "jobs": 3, "hours": 0.03}]
    assert plan["rehearsal"]["sha256"] == hashlib.sha256((root / SCRIPT).read_bytes() + (root / "notes/journal-writeups/999.launch.json").read_bytes()).hexdigest()
    assert plan["rehearsal"]["ok"] is True and all(c["ok"] for c in plan["rehearsal"]["checks"]) and plan["charts"] == [CHART]
    assert set(plan) == {"project", "machine", "script", "args", "command", "jobs", "gpuHours", "stages", "results", "rehearsal", "wandb", "charts"}
    assert '"ready": true' in capsys.readouterr().out
    journal_writeup.main(["launch-status", NN])
    assert sent[1] == ("GET", f"/api/experiments/launch?id={NN}", None)
    # a script changed after the rehearsal: nothing is sent
    (root / SCRIPT).write_text((root / SCRIPT).read_text() + "\n# changed\n")
    git(root, "commit", "-qam", "change")
    with pytest.raises(SystemExit, match="Rehearse again"):
        journal_writeup.main(["launch", NN])
    assert len(sent) == 2


# ---- journal_writeup.py charts


def test_charts_file_problems():
    assert journal_writeup.charts_problems(NN, CHARTS_FILE) == []
    assert journal_writeup.charts_problems(NN, dict(CHARTS_FILE, charts=[dict(CHART, key=f"c{i}") for i in range(8)])) == []
    found = " | ".join(journal_writeup.charts_problems(NN, dict(CHARTS_FILE, charts=[dict(CHART, key=f"c{i}") for i in range(9)])))
    assert "9 charts, the limit is 8" in found
    found = " | ".join(journal_writeup.charts_problems(NN, dict(CHARTS_FILE, charts=[dict(CHART, caption="x" * 301)])))
    assert "caption: must be text of at most 300 characters" in found
    found = " | ".join(journal_writeup.charts_problems(NN, dict(CHARTS_FILE, wandb={"entity": "someone", "project": "p"})))
    assert "wandb: must be {entity, project, group}" in found
    found = " | ".join(journal_writeup.charts_problems(NN, dict(CHARTS_FILE, wandb={"entity": "", "project": "p", "group": ""})))
    assert "wandb.entity: must not be empty" in found
    found = " | ".join(journal_writeup.charts_problems(NN, dict(CHARTS_FILE, results="/abs", charts=[dict(CHART, key="a b", metrics=["03_training/loss"] * 9)])))
    assert "results: must be a path inside the repository" in found and "key: must be 1 to 40" in found and "1 to 8 metric names" in found
    assert journal_writeup.charts_problems(NN, {k: v for k, v in CHARTS_FILE.items() if k != "wandb"}) == ["missing field 'wandb'"]


def test_charts_take_builds_the_file_and_uploads_it(repo, monkeypatch, capsys, tmp_path):
    root, env = repo
    (root / "notes/journal-writeups" / f"{NN}.launch.json").unlink()
    monkeypatch.setattr(journal_writeup, "ROOT", root)
    sent = []
    monkeypatch.setattr(journal_writeup, "call", lambda method, path, body=None: sent.append((method, path, body)) or {"success": True, "data": {}})
    taken = tmp_path / "charts.json"
    target = root / "notes/journal-writeups" / f"{NN}.charts.json"
    # refused: nothing is written
    taken.write_text(json.dumps({"charts": [dict(CHART, caption="x" * 301)]}))
    with pytest.raises(SystemExit, match="was not written"):
        journal_writeup.main(["charts", NN, "--take", str(taken), "--results", RESULTS])
    with pytest.raises(SystemExit, match="not inside the repository"):
        journal_writeup.main(["charts", NN, "--take", str(taken), "--results", "/tmp"])
    assert not target.exists() and not sent
    taken.write_text(json.dumps({"charts": [CHART]}))
    journal_writeup.main(["charts", NN, "--take", str(taken), "--results", str(root / RESULTS)])
    written = json.loads(target.read_text())
    assert target.read_text().endswith("\n")
    assert written == {"experiment": NN, "results": RESULTS, "charts": [CHART],
                       "wandb": {"entity": "7adamyasingh-rutgers-university", "project": "so-arm101-v2-scaling", "group": ""}}
    assert sent == [("PUT", "/api/experiments/charts", {"id": NN, "charts": {k: written[k] for k in ("results", "wandb", "charts")}})]
    assert f"{NN}: charts uploaded (1 charts)" in capsys.readouterr().out
    # a second take keeps the file's results and W&B address unless the analysis gives a complete one
    wandb = {"entity": "e", "project": "p", "group": "g"}
    taken.write_text(json.dumps({"charts": [CHART, dict(CHART, key="two")], "wandb": wandb}))
    journal_writeup.main(["charts", NN, "--take", str(taken), "--results", "artifacts/elsewhere"])
    written = json.loads(target.read_text())
    assert written["results"] == RESULTS and written["wandb"] == wandb and len(written["charts"]) == 2
    journal_writeup.main(["charts-check", NN])
    assert "1 charts files are valid." in capsys.readouterr().out
    # the journal does not answer: the file is kept and the command fails
    def down(method, path, body=None):
        raise SystemExit("The journal refused: unknown endpoint")
    monkeypatch.setattr(journal_writeup, "call", down)
    with pytest.raises(SystemExit, match="NOT uploaded"):
        journal_writeup.main(["charts", NN])
    assert json.loads(target.read_text()) == written
