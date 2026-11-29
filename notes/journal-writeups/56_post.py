#!/usr/bin/env python3
"""Builds the post of experiment 56 (`post` in 56.json) from the run's own files.

Every point on a chart and every count in a table is read here from
artifacts/.../experiments/vla_best_sim_20261122. The ACT baseline rows and the sample counts are the ones
in notes/vla-best-sim-20261122.md. Run it again after the files change:

    python notes/journal-writeups/56_post.py && python tools/journal_writeup.py check 56
"""
import glob
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/vla_best_sim_20261122"
WANDB = "https://wandb.ai/7adamyasingh-rutgers-university/so-arm101-v2-scaling/runs/"
BAR = 3.5e-4   # the loss bar written in the note before the full pi0.5 run


def lines(path):
    return [json.loads(line) for line in (RUN / path).read_text().splitlines() if line.strip()]


def sig(value, digits=4):
    return float(f"{value:.{digits}g}")


def curve(path, key):
    """The held-out curve after step 0 (the untrained point is far off the top of a log chart)."""
    return [[row["step"], sig(row[key])] for row in lines(path) if row["step"] > 0]


def rollouts(name):
    """One policy's held-out rollouts: {placement: [outcome of each try]}, plus its summary."""
    result = json.loads(next((RUN / name).glob("*result.json")).read_text())
    summary = (result.get("rollouts") or result["heldout"])["30"]
    evaluation = json.loads(Path(glob.glob(str(RUN / name / "evaluations/exec30/policies/*/evaluation.json"))[0]).read_text())
    rows = evaluation.get("rollouts") or evaluation.get("episodes") or evaluation["results"]
    tries = {}
    for row in sorted(rows, key=lambda r: (r["scenario_id"], r["repeat"])):
        tries.setdefault(row["scenario_id"], []).append("success" if row["success"] else row["failure_category"])
    return tries, summary, result


CODES = {"success": "s", "safety_invalidation": "x", "not_settled": "n", "pickup_incomplete": "p"}
WORDS = {"safety_invalidation": "safety", "not_settled": "not settled", "pickup_incomplete": "pickup incomplete"}
POLICIES = [("smolvla_ft", "SmolVLA, fine-tuned"), ("rl_smolvla", "SmolVLA, after RL"), ("pi05_ft", "pi0.5, half run"), ("pi05_ft_10k", "pi0.5, full run")]
data = {name: rollouts(name) for name, _ in POLICIES}
wins = {name: data[name][1]["successes"] for name, _ in POLICIES}


def grid_row(name, label, gap=False):
    tries = data[name][0]
    return {"label": label, "cells": ["".join(CODES[o] for o in tries[p]) for p in sorted(tries)], "total": f"{wins[name]} / 30", "gap": gap}


def numbers_row(name, label):
    s = data[name][1]
    failed = ", ".join(f"{n} {WORDS[k]}" for k, n in sorted(s["categories"].items(), key=lambda kv: -kv[1]) if k != "success")
    return [label, str(s["successes"]), str(s["pickups"]), f"{s['closure']['lateral_median_mm']:.1f} mm", failed]


# pi0.5 full run: loss on each held-out placement, coloured by what its three rollouts did.
full_tries, _, full_result = data["pi05_ft_10k"]
pose_bars = []
for pose, loss in sorted(full_result["final"]["per_pose"].items()):
    outcomes = full_tries[pose]
    won = outcomes.count("success")
    tone = "good" if won == len(outcomes) else "warn" if "not_settled" in outcomes else "bad"
    pose_bars.append({"label": str(int(pose.split("_")[1])), "value": sig(loss), "tone": tone, "top": f"{won}/{len(outcomes)}"})

# RL: the training success rate in blocks of 20 updates, and the 20-episode monitor.
metrics = lines("rl_smolvla/metrics.jsonl")
blocks = [metrics[i:i + 20] for i in range(0, len(metrics), 20)]
train = [[round(statistics.mean(m["episodes"] for m in b)), sig(statistics.mean(m["train"]["success_rate"] for m in b), 3)] for b in blocks]
miss = [statistics.mean(m["train"]["closure_lateral_median_mm"] for m in b) for b in blocks]
monitor = [[int(m["episodes"]), m["success_rate"]] for m in data["rl_smolvla"][2]["monitor_history"]]

loss_full, loss_full_median = curve("pi05_ft_10k/heldout_curve.jsonl", "heldout_start_90"), curve("pi05_ft_10k/heldout_curve.jsonl", "median")
loss_half, loss_smol = curve("pi05_ft/heldout_curve.jsonl", "heldout_start_90"), curve("smolvla_ft/heldout_curve.jsonl", "heldout_start_90")
e = lambda v: f"{v:.1e}".replace("e-0", "e-")
link = lambda name, label: f"[{label}]({WANDB}{data[name][2]['wandb']['id']})"

scoreboard = {"type": "bars", "of": 30, "rows": [
    {"label": "ACT, seed 101", "value": 24, "note": "5.12 M samples", "tone": "grey"},
    {"label": "ACT, seed 202", "value": 21, "note": "5.12 M", "tone": "grey"},
    {"label": "pi0.5, full run", "value": wins["pi05_ft_10k"], "note": "0.32 M", "tone": "accent", "strong": True},
    {"label": "SmolVLA + RL", "value": wins["rl_smolvla"], "note": "0.96 M + RL", "tone": "blue"},
    {"label": "SmolVLA", "value": wins["smolvla_ft"], "note": "0.96 M", "tone": "blue"},
    {"label": "pi0.5, half run", "value": wins["pi05_ft"], "note": "0.16 M", "tone": "soft"},
]}
text = lambda t: {"kind": "text", "text": t}
fig = lambda figure, caption: {"kind": "figure", "figure": figure, "caption": caption}

post = {
    "title": "56. Can the big pretrained models match ACT on the recipe that works?",
    "tldr": "Yes for pi0.5, once I let it finish training. It ties ACT on a sixteenth of the data, so it is worth carrying forward. SmolVLA is still behind.",
    "sections": [
        {"name": "Problem",
         "gist": "ACT works, and the two big pretrained models did badly in October. But they were never tested on the recipe I have changed almost everything about since.",
         "story": [
             text("ACT is the small policy that works for us. It picks up the cube most of the time in sim and lifts it on the real arm. The two VLAs (big pretrained vision-language-action models, pi0.5 and SmolVLA) were last tested in October, and they did badly. But since then I changed almost everything about the recipe: a new gripper, a measured servo model, a higher lift, replanning three times as often. None of that ever reached the VLAs."),
             text("*How we know:* in October pi0.5 got half of the held-out placements and SmolVLA got almost none, while ACT on the new recipe gets most of them. What I didn't know was whether the VLAs were worse at this task or just stuck on the old recipe."),
         ],
         "detail": [
             {"kind": "table", "head": ["Held-out successes of 30", "October recipe", "Today's recipe"],
              "rows": [["ACT", "", "21 and 24 (two seeds)"], ["pi0.5", "15", "not tested"], ["SmolVLA", "2", "not tested"]]},
             text("October used the older SO-100 gripper scene and a 25 mm lift."),
         ]},
        {"name": "Experiment",
         "gist": "I fine-tuned pi0.5 and SmolVLA on the exact data and scene the tuned ACT used, and scored them on the same held-out placements. Then I ran RL on top of SmolVLA.",
         "story": [
             text("Take the recipe out of the picture. I fine-tuned both VLAs (fine-tuning is basically continuing to train a pretrained model on our own data) on the exact data and scene the tuned ACT used, then scored them on the same ten held-out cube placements, three tries each. Then I ran RL on top of SmolVLA."),
             text("*What we hope to learn:* if the VLAs reach ACT, the recipe was the gap and they are worth building on. If they don't, the model is the limit for this task."),
         ],
         "detail": [
             {"kind": "table", "head": ["", ""], "rows": [
                 ["Data", "capture_v2, 7,150 placements"],
                 ["Scene", "so101_servo_lift100_rel30, replanning every 30 steps"],
                 ["SmolVLA", "30,000 steps, batch 32"],
                 ["pi0.5", "LoRA rank 16, first 5,000 steps, then a fresh 10,000-step run"],
                 ["RL", "PPO on SmolVLA's output head, 20,000 episodes"],
                 ["Bar for the full pi0.5 run", "at least 14 of 30, and held-out loss at or below 3.5e-4"],
             ]},
         ]},
        {"name": "Predictions",
         "gist": "I wrote down two bars before the full pi0.5 run. It cleared the rollout bar and cleared the loss bar on the median only.",
         "story": [{"kind": "predictions", "items": [
             {"text": "The full pi0.5 run scores at least 14 of 30, which is what SmolVLA's fine-tune got.", "result": "held"},
             {"text": "Its held-out loss on the first move down to the cube ends at or below 3.5e-4.", "result": "half"},
         ]}],
         "detail": [text("Half, because the loss passes on the median across the ten placements and fails on the mean. Clearing both was the condition for running RL on pi0.5. The bar is written in `notes/vla-best-sim-20261122.md`.")]},
        {"name": "Outcome",
         "gist": "pi0.5 reached ACT's weaker seed on a sixteenth of the data. SmolVLA did not, even with RL.",
         "story": [
             text("pi0.5 reached ACT. SmolVLA did not:"),
             fig(scoreboard, "Held-out successes out of 30. The full pi0.5 run is 10,000 steps and the half run is 5,000."),
             text("pi0.5 cleared the rollout bar easily and cleared the loss bar only on the median. So the next call is whether to queue RL on the full-length pi0.5. What I still don't know is how any of this holds on the real arm or on a second seed."),
         ],
         "detail": [
             {"kind": "table", "head": ["Policy", "Wins", "Pickups", "Sideways miss", "How the rest failed"], "rows": [
                 ["ACT, seed 101", "24", "27", "5.2 mm", "6 safety"],
                 ["ACT, seed 202", "21", "24", "5.2 mm", "9 safety"],
                 numbers_row("pi05_ft_10k", "pi0.5, full run"), numbers_row("rl_smolvla", "SmolVLA + RL"),
                 numbers_row("smolvla_ft", "SmolVLA"), numbers_row("pi05_ft", "pi0.5, half run"),
             ]},
             text("Sideways miss is the median distance between the jaws and the cube when they close. The grasp tolerates 8 mm."),
         ]},
        {"name": "Why · training length",
         "gist": "**The first pi0.5 score was my fault.** I cut that run in half to fit a night, and its loss was still falling.",
         "story": [
             text("**The first pi0.5 score was my fault.** I cut that run in half to fit it into one night, and it scored worse than October. Think pulling a cake out at half time. The loss was still heading down when I stopped it. Before the full run I wrote down a bar for it, and it finished with its median under the bar and its mean still above. SmolVLA got three times the steps and still ends well above both."),
             fig({"type": "lines", "x": "training steps", "log": True,
                  "series": [
                      {"name": "SmolVLA, mean", "tone": "blue", "points": loss_smol, "end": f"SmolVLA {e(loss_smol[-1][1])}"},
                      {"name": "pi0.5 half run, mean", "tone": "soft", "points": loss_half},
                      {"name": "pi0.5 full run, median", "tone": "accent", "dashed": True, "points": loss_full_median, "end": f"median {e(loss_full_median[-1][1])}"},
                      {"name": "pi0.5 full run, mean", "tone": "accent", "points": loss_full, "end": f"mean {e(loss_full[-1][1])}"},
                  ],
                  "marks": [{"y": BAR, "label": f"the bar, {e(BAR)}"}],
                  "callouts": [{"x": loss_half[-1][0], "y": loss_half[-1][1], "label": f"half run stops here, {e(loss_half[-1][1])}", "tone": "soft"}]},
                 f"**Held-out loss on the first move down to the cube, log scale.** Runs: {link('pi05_ft_10k', 'pi0.5 full')}, {link('pi05_ft', 'pi0.5 half')}, {link('smolvla_ft', 'SmolVLA')}."),
         ],
         "detail": [text("Scored on the 10 held-out placements every 1,000 steps for pi0.5 and every 2,500 for SmolVLA. The untrained starting points are far off the top of the chart. Files: `pi05_ft_10k/heldout_curve.jsonl`, `pi05_ft/heldout_curve.jsonl`, `smolvla_ft/heldout_curve.jsonl`.")]},
        {"name": "Why · which placements",
         "gist": "**The whole jump is six placements.** Two more fail for every policy, so those are about the task.",
         "story": [
             text("**The whole jump is six placements.** Read the two pi0.5 rows against each other. Same model, twice the steps, and six placements go from failing to clean. Placements 0 and 9 fail for every policy. It is like a quiz where every student misses the same two questions: blame the questions. For SmolVLA, RL fixed placement 4, where it used to set the cube down off-target, and won one more try each on 5 and 7. Its safety stops did not move."),
             fig({"type": "outcomes", "column": "placement",
                  "legend": [{"code": "s", "label": "success", "tone": "good"}, {"code": "x", "label": "safety stop", "tone": "bad"},
                             {"code": "n", "label": "cube not settled", "tone": "warn"}, {"code": "p", "label": "pickup incomplete", "tone": "grey"}],
                  "rows": [grid_row("smolvla_ft", "SmolVLA, fine-tuned"), grid_row("rl_smolvla", "SmolVLA, after RL"),
                           grid_row("pi05_ft", "pi0.5, half run", gap=True), grid_row("pi05_ft_10k", "pi0.5, full run")]},
                 "**Every held-out rollout.** One bar is one try."),
         ],
         "detail": [text("A safety stop means the arm hit a limit and the rollout was thrown out. Not settled means the cube was set down but not resting inside the target square. Files: each run's `evaluations/exec30/.../evaluation.json`.")]},
        {"name": "Why · loss vs outcome",
         "gist": "**The loss does not tell you which placements fail.** The placement with the worst loss works every time.",
         "story": [
             text("**The loss does not tell you which placements fail.** You would expect the worst loss to mean a failed pickup. Turns out placement 4 has the worst loss of all and works every time, while 2 and 9 sit under the bar and never work. The loss only grades the first move down to the cube, and these failures come later in the episode. A good first step does not mean you finish the walk."),
             fig({"type": "columns", "x": "held-out placement", "log": True, "bars": pose_bars, "marks": [{"y": BAR, "label": "the bar"}]},
                 "**The full pi0.5 run: loss per placement, labelled with its rollouts.** On 0 and 2 the arm stops on a joint limit hold. On 9 it sets the cube down 2.5 to 2.8 mm outside the margin."),
         ],
         "detail": [text("Placements 0 and 4 are what lift the mean above the bar. File: `pi05_ft_10k/pi05_result.json`.")]},
        {"name": "Why · RL",
         "gist": "**RL helped SmolVLA a little.** The monitor number in the write-up is noise.",
         "story": [
             text("**RL helped SmolVLA a little, and the monitor is noise.** The write-up says the monitor went from 0.50 to 0.60. That is its first and last points and nothing in between. Each reading is twenty episodes, which is like judging a coin by twenty flips. The smoothed training curve is the one to believe, and it creeps up by a few points."),
             fig({"type": "lines", "x": "RL episodes", "log": False,
                  "series": [
                      {"name": "monitor, 20 episodes each", "tone": "grey", "thin": True, "points": monitor},
                      {"name": "training episodes, mean of 20 updates", "tone": "blue", "points": train, "end": f"{train[-1][1]:.2f}"},
                  ]},
                 f"**Success rate over 20,000 RL episodes.** Training episodes have exploration noise and randomized physics, so they sit below the held-out score. Over the run the median sideways miss at the cube went from {miss[0]:.1f} to {miss[-1]:.1f} mm. Run: {link('rl_smolvla', 'SmolVLA RL')}."),
         ],
         "detail": [text(f"{len(metrics)} updates of 60 episodes each, 10.3 hours. The monitor is read every 480 episodes. Files: `rl_smolvla/metrics.jsonl`, `rl_smolvla/result.json`.")]},
        {"name": "Can I trust it?",
         "gist": "The comparison is fair on data, scene and test placements. It is one seed, in simulation, on unequal training budgets.",
         "story": [{"kind": "checks", "items": [
             {"text": "Same training data, scene and held-out placements as the tuned ACT.", "ok": True},
             {"text": "Every run logged held-out and training loss at each chunk start, plus where the jaws were when they closed.", "ok": True},
             {"text": "Both follow-up runs finished, and I checked them down to the per-rollout telemetry files.", "ok": True},
             {"text": "Unequal budgets. ACT saw 5.12 M samples, SmolVLA 0.96 M plus RL, and pi0.5 0.32 M at most.", "ok": False},
             {"text": "One seed. On ACT a second seed moves the score by three rollouts.", "ok": False},
             {"text": "Simulation only, on the nominal servo. Nothing here ran with soft servos, randomized physics or the real arm.", "ok": False},
             {"text": "The pi0.5 trainer does not log how much the policy corrects on its final approach, so that comparison with ACT is missing.", "ok": False},
             {"text": "The step counts were set by what fits a night on one GPU, not by where the curves flatten: pi0.5 and SmolVLA were both still improving when they stopped. Their settings were hand-picked in October and never swept, while ACT had a sweep.", "ok": False},
         ]}],
         "detail": [text("The missing log is the step-179-to-250 correction summary in `tools/pi05_finetune.py`. The same tool leaves a stale step in `progress.json` when a run ends (4,000 for the half run, 9,000 for the full one), so read the step from the result file.")]},
        {"name": "Takeaway",
         "gist": "The bad pi0.5 number was measuring my schedule, not the model.",
         "story": [text("The bad pi0.5 number was measuring my schedule, not the model. Before you call a model worse, give it the same recipe and the same full training as the baseline. And count your independent tries: \"30 rollouts\" here is really ten placements, because the three tries almost always agree.")],
         "detail": []},
        {"name": "What next",
         "gist": "The proper redo is folded into experiment 65's sweep. Beyond that: RL on the full pi0.5, both winners under soft servos, and the limit hold that kills placements 0 and 2.",
         "story": [
             text("I decided on Nov 28 not to rerun this experiment by itself. Its redo, pi0.5 trained until the curve stops falling, swept, on several seeds, is part of experiment 65's sweep, against the ACT baseline that experiment 60 is rebuilding. So read the scores here as a floor for pi0.5, not a verdict."),
             {"kind": "next", "items": [
             {"title": "Run RL on the full-length pi0.5",
              "why": "It cleared the rollout bar, and on placement 9 it misses the target square by under 3 mm. Same setup as SmolVLA's RL: 20,000 episodes with randomized physics."},
             {"title": "Test the full pi0.5 and SmolVLA + RL under soft servos and randomized physics",
              "why": "Checks whether pi0.5 still matches ACT there. ACT seed 202 gets 17 of 30 with real-like servos and 14 of 30 with randomized physics."},
             {"title": "Try clipping instead of holding on placements 0 and 2",
              "why": "Both remaining pi0.5 safety stops come from the hold that freezes the arm when one step of the descent asks for more than the 20-unit limit."},
         ]}],
         "detail": []},
        {"name": "How it ran",
         "gist": "All seven stages finished. One import error and one GPU collision on the way.",
         "story": [
             {"kind": "listing", "text": "\n".join([
                 "job   what                          result",
                 "257   SmolVLA rehearsal             ok",
                 "256   pi0.5 rehearsal               failed   stale .pth, import lerobot",
                 "260   pi0.5 rehearsal, again        ok       PYTHONPATH set",
                 f"259   SmolVLA fine-tune, 30k steps  ok       {wins['smolvla_ft']} of 30   75 to 3 samples/s for 15 min",
                 f"262   pi0.5 fine-tune, 5k steps     ok        {wins['pi05_ft']} of 30   cut from 6k",
                 "263   SmolVLA RL rehearsal          ok",
                 f"264   SmolVLA RL, 20k episodes      ok       {wins['rl_smolvla']} of 30   10.3 h",
                 f" 10   pi0.5 fine-tune, 10k steps    ok       {wins['pi05_ft_10k']} of 30   13.0 h, Nov 26",
             ])},
             text("Two things went wrong, both boring. The pi0.5 environment had a stale path file, so its rehearsal could not import lerobot until I set `PYTHONPATH`. Then a second GPU job started on a side socket while SmolVLA was training, and SmolVLA slowed to a crawl for fifteen minutes. One GPU, one job."),
         ],
         "detail": [
             {"kind": "command", "text": "bash simulation_code/queue_vla_best_sim_20261122.sh"},
             text("Re-queues jobs 256 to 264. Committed in `d97317c`, `81bec6d`, `4620124`. Missing: a research-log entry."),
             {"kind": "files", "files": [
                 {"path": "notes/vla-best-sim-20261122.md", "note": "the note, with the bar written before the long run"},
                 {"path": "simulation_code/queue_vla_best_sim_20261122.sh", "note": "the queue, jobs 256 to 264"},
                 {"path": "experiments/vla_best_sim_20261122/pi05_ft_10k/", "note": "pi0.5 at 10,000 steps: result, loss curve, rollouts"},
                 {"path": "experiments/vla_best_sim_20261122/pi05_ft/", "note": "pi0.5 at 5,000 steps"},
                 {"path": "experiments/vla_best_sim_20261122/smolvla_ft/", "note": "SmolVLA fine-tune"},
                 {"path": "experiments/vla_best_sim_20261122/rl_smolvla/", "note": "SmolVLA RL: per-update metrics and the monitor"},
                 {"path": "notes/journal-writeups/56_post.py", "note": "builds this post from those files"},
             ]},
         ]},
    ],
}

path = Path(__file__).with_name("56.json")
writeup = json.loads(path.read_text())
writeup["run"].pop("post", None)   # where it was before the two tabs became one
writeup["post"] = post
path.write_text(json.dumps(writeup, indent=2, ensure_ascii=False) + "\n")
print(f"56: post written, {len(post['sections'])} sections")
