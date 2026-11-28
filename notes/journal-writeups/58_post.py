#!/usr/bin/env python3
"""Builds the post of experiment 58 (`post` in 58.json) from the run's own files.

Scores come from report.json, lift heights from each cell's rows_control.json, the elbow probe from each cell's
result.json, and the stored frame stride from the three captures' manifests. Predictions, trust checks and
follow-ups are the ones already in 58.json, reworded. Run it again after the files change:

    python notes/journal-writeups/58_post.py && python tools/journal_writeup.py check 58
"""
import glob
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments"
RUN = EXPERIMENTS / "inherited_generalization_20261127"
SOFT, STIFF = "so101_servo", "so101"

report = json.loads((RUN / "report.json").read_text())
row = {(r["policy"], r["execute"]): r for r in report["table"]}
score = lambda policy, scene, key="successes", execute=30: row[(policy, execute)][scene][key]
mean = lambda policies, scene, key="successes", execute=30: statistics.mean(score(p, scene, key, execute) for p in policies)
TEST, CONTROL = ["test_s202", "test_s101"], ["control_s202", "control_s101"]
BAR = report["supported_at"]


def cell(policy, scene=SOFT):
    return RUN / "cells" / f"{policy}_exec30__{scene}"


def lift_mm(policy, scene=SOFT):
    """Median over the 100 placements of how high the cube got, in mm."""
    rows = json.loads((cell(policy, scene) / "rows_control.json").read_text())
    return round(statistics.median(1000 * r["max_height_gain_m"] for r in rows), 1)


def elbow(policy):
    return json.loads((cell(policy) / "result.json").read_text())["metrics"]["swap_elbow"]


def stride(capture):
    found = set()
    for path in glob.glob(str(EXPERIMENTS / capture / "*.json")):
        found.update(int(m) for m in re.findall(r'"frame_row_stride":\s*(\d+)', Path(path).read_text()))
    assert len(found) == 1, (capture, found)
    return found.pop()


STRIDES = {"cap2400": stride("so101_benchmark_20261106/so101/cap2400"), "cap4800": stride("so101_benchmark_20261106/so101/cap4800"),
           "capture7200": stride("physics_v2_20261108/capture7200")}
old = json.loads(Path(__file__).with_name("58.json").read_text())
text = lambda t: {"kind": "text", "text": t}
fig = lambda figure, caption: {"kind": "figure", "figure": figure, "caption": caption}
NAMES = [("floor", "base_act", "floor: whole demos, stiff only"), ("control", "control_s202", "control, seed 202"), ("control", "control_s101", "control, seed 101"),
         ("test", "test_s202", "test, seed 202"), ("test", "test_s101", "test, seed 101"), ("test_all", "test_all_s202", "test with all the data"),
         ("ceiling", "physv2_act", "ceiling: whole demos, every strength")]
three = lambda policy, scene, execute: " / ".join(str(score(policy, scene, k, execute)) for k in ("a", "pickups", "successes"))

scoreboard = {"type": "bars", "of": 100, "rows": [
    {"label": "ceiling", "value": score("physv2_act", SOFT), "note": "whole demos, every strength", "tone": "grey"},
    {"label": "test, seed 101", "value": score("test_s101", SOFT), "note": "approach on every strength", "tone": "accent", "strong": True},
    {"label": "test, seed 202", "value": score("test_s202", SOFT), "note": "", "tone": "accent", "strong": True},
    {"label": "test with all the data", "value": score("test_all_s202", SOFT), "note": "three times the demos", "tone": "soft"},
    {"label": "control, both seeds", "value": int(mean(CONTROL, SOFT)), "note": "approach on stiff only", "tone": "grey"},
    {"label": "floor", "value": score("base_act", SOFT), "note": "whole demos, stiff only", "tone": "grey"},
]}
reach = {"type": "bars", "of": 100, "rows": [r for policy, label in [("test_s202", "test, seed 202"), ("test_s101", "test, seed 101"), ("test_all_s202", "test with all the data"), ("physv2_act", "ceiling")] for r in (
    {"label": f"{label}: got there", "value": score(policy, SOFT, "a"), "note": "", "tone": "blue"},
    {"label": f"{label}: picked up", "value": score(policy, SOFT, "pickups"), "note": "", "tone": "accent"})]}
sag = {"type": "columns", "x": "median peak lift on soft servos, mm", "log": False, "marks": [{"y": 20, "label": "pickup bar, 20 mm"}], "bars": [
    {"label": "test, seed 202", "value": lift_mm("test_s202"), "tone": "accent", "top": f"{lift_mm('test_s202')} mm"},
    {"label": "test, seed 101", "value": lift_mm("test_s101"), "tone": "accent", "top": f"{lift_mm('test_s101')} mm"},
    {"label": "test, all the data", "value": lift_mm("test_all_s202"), "tone": "soft", "top": f"{lift_mm('test_all_s202')} mm"},
]}
probe = {"type": "bars", "of": 100, "rows": [r for policy, label in [("test_s202", "test, seed 202"), ("test_s101", "test, seed 101"), ("test_all_s202", "test with all the data"), ("control_s202", "control, seed 202"), ("control_s101", "control, seed 101")] for r in (
    {"label": f"{label}: soft elbow", "value": elbow(policy)["control_pickups"], "note": "", "tone": "grey"},
    {"label": f"{label}: elbow stiffened", "value": elbow(policy)["probe_pickups"], "note": "", "tone": "good"})]}
expected = round(statistics.mean(row[(p, 30)]["predicted_soft_pickups"] for p in TEST))
stages = [(s["name"], {"done": "ok", "trouble": "trouble"}.get(s["state"], s["state"])) for s in old["run"]["stages"]]
width = max(len(name) for name, _ in stages) + 2

post = {
    "title": "58. If a policy learns the approach on every servo strength, does the whole pick-up come with it?",
    "tldr": "Halfway. The approach carries over, and the arm grasps the cube every time it gets there. But the lift was only ever practiced on stiff servos, so on the soft elbow it sags, and about half the pickups stop just under the bar.",
    "sections": [
        {"name": "Problem",
         "gist": "A policy trained on stiff servos fails on the real arm's soft ones. Whole demonstrations on every servo strength fix that, but they are the expensive kind of data.",
         "story": [
             text("The real arm has a soft elbow: under load it settles short of where it was told to go. A policy trained only on stiff servos works on stiff servos and falls apart on soft ones. Training on whole demonstrations across every servo strength fixes it, but whole demonstrations are the expensive data. The cheap data is just the approach, the part before the jaws close."),
             text("*How we know:* the stiff-only policy picks up the cube most of the time on stiff servos and never on soft ones, while the policy trained on every strength does well on soft. What I didn't know was whether the cheap half is enough: teach the approach everywhere, the rest in one place, and hope the rest comes along."),
         ],
         "detail": [{"kind": "table", "head": ["Baseline, replanning every 30 actions", "Stiff servos", "Soft servos"], "rows": [
             ["Floor: whole demos, stiff only", f"{score('base_act', STIFF)} of 100", f"{score('base_act', SOFT)} of 100"],
             ["Ceiling: whole demos, every strength", f"{score('physv2_act', STIFF)} of 100", f"{score('physv2_act', SOFT)} of 100"]]}]},
        {"name": "Experiment",
         "gist": "The test policy gets whole demonstrations on stiff servos only, plus approach-only demonstrations on every servo strength. The control gets the same amounts, all on stiff servos.",
         "story": [
             text("I split a demonstration in two. The approach is everything up to the moment the jaws close. The rest is the grasp, lift, carry and set-down. The test policy sees whole demonstrations on stiff servos only, plus approach-only demonstrations where each episode draws its own servo strength from soft to stiff. The control is the same recipe with the approach-only part on stiff servos too, so the only difference is where the approach was practiced."),
             text("*What we hope to learn:* if test works on soft servos and control does not, a skill inherits the reach of the skill under it, and we can train low skills on broad cheap data and high skills on narrow expensive data. If test fails too, every skill needs its own broad data."),
         ],
         "detail": [{"kind": "table", "head": ["", ""], "rows": [
             ["Test", "2,400 whole demos on stiff servos + 4,800 approach-only across servo strengths"],
             ["Control", "2,400 whole + 4,800 approach-only, all on stiff servos"],
             ["Test with all the data", "7,200 whole on stiff + 7,143 approach-only across strengths, one seed, not in the decision"],
             ["Where a demo is cut", f"action {report['closure_step']} of 480, just before the jaws close"],
             ["Training", "ACT, 40,000 steps, seeds 202 and 101"],
             ["Scoring", "100 unseen placements on each scene, replanning every 30 and every 90 actions"],
             ["Counts as getting there", f"jaws within {round(1000 * report['a_tolerance_m'])} mm of the teacher's closing pose at action {report['closure_step']}"],
             ["Decision rule", f"supported if test reaches {BAR} of 100 on soft servos and control stays under {report['refuted_below']}; refuted if test is under {report['refuted_below']}"],
         ]}]},
        {"name": "Predictions",
         "gist": "I wrote five predictions down before the run. Two held, including the decision rule. Three failed.",
         "story": [{"kind": "predictions", "items": [
             {"text": "On soft servos the test policy gets to the cube at least 60 times in 100, and the control under 20.", "result": "held"},
             {"text": "On soft servos test picks the cube up about as often after a good approach as it does on stiff servos.", "result": "failed"},
             {"text": "The decision rule: test reaches 38 of 100 on soft servos and control stays under 20.", "result": "held"},
             {"text": "Test keeps at least 70 of 100 on stiff servos.", "result": "failed"},
             {"text": "The run with all the data scores at least as high as test on soft servos.", "result": "failed"},
         ]}],
         "detail": [text(f"The second prediction expected about {expected} pickups on soft servos and got {mean(TEST, SOFT, 'pickups'):g}. The fourth got {mean(TEST, STIFF):g} against the bar of 70. The fifth got {score('test_all_s202', SOFT)} against test's {mean(TEST, SOFT):g}. The predictions file is `notes/inherited-generalization-20261127-predictions.json`.")]},
        {"name": "Outcome",
         "gist": "Test cleared the bar I set and control scored nothing, so the hypothesis is supported. But test is still only half as good as training on whole demonstrations everywhere.",
         "story": [
             text("Supported, by the rule I wrote down. Both test seeds landed right on the bar and the control never succeeded once:"),
             fig(scoreboard, f"**Successes out of 100 on soft servos, replanning every 30 actions.** The bar to clear was {BAR}."),
             text("So the approach did carry the rest of the task onto servos it had never been practiced on. Just not all of it. The interesting part is where the other half went, and why the run with three times the data did worse."),
         ],
         "detail": [
             {"kind": "table", "head": ["Policy", "Replan", "Stiff: got there / picked up / success", "Soft: got there / picked up / success"],
              "rows": [[label, str(execute), three(policy, STIFF, execute), three(policy, SOFT, execute)] for execute in (30, 90) for _, policy, label in NAMES]},
             text("Each cell is out of 100 placements. Source: `report.json`."),
         ]},
        {"name": "Why · it gets there",
         "gist": "**The approach transferred completely.** On soft servos test reaches the cube about as often as the policy trained on whole demonstrations everywhere. It loses the cube afterwards.",
         "story": [
             text("**The approach transferred completely.** On soft servos the test policy gets its jaws to the cube nearly as often as the ceiling does, and the control almost never. So the cheap data did its job. The gap opens after that: of the times it gets there, test finishes the pickup about half the time, and the run with all the data far less. Think of a relay where the first runner is now as fast as anyone, and the baton keeps getting dropped at the handoff."),
             fig(reach, "**Soft servos: how often each policy got to the cube, and how often it then picked it up.** Out of 100."),
         ],
         "detail": [text("The automatic analysis read the per-step traces and found that every single time test or the all-data run got there, it also closed a clean grasp and lifted the cube at least 10 mm. I did not recompute that count. Files: `cells/*_exec30__so101_servo/trace_control.npz`.")]},
        {"name": "Why · the lift sags",
         "gist": "**The grasp is fine. The lift comes up short.** The lift was only practiced on stiff servos, and a soft elbow sags under the cube, right down onto the height that counts as a pickup.",
         "story": [
             text("**The grasp is fine. The lift comes up short.** A pickup only counts if the cube rises 20 mm. The teacher lifts to about 30. The policy learned that lift on stiff servos, where the arm goes where it is told. On a soft elbow the same commands sag under the cube's weight, and the cube tops out almost exactly at the line. It is like learning to lift a box with a rigid arm and then doing it with a tired one: same motion, a little lower."),
             fig(sag, "**Median height the cube reached on soft servos.** A pickup needs 20 mm, so these policies are being graded on a coin flip around the bar."),
         ],
         "detail": [
             {"kind": "table", "head": ["Policy", "Median lift, soft servos", "Median lift, stiff servos"],
              "rows": [[label, f"{lift_mm(p)} mm", f"{lift_mm(p, STIFF)} mm"] for p, label in [("test_s202", "test, seed 202"), ("test_s101", "test, seed 101"), ("test_all_s202", "test with all the data")]]},
             text("Medians over all 100 placements, replanning every 30 actions. Source: `max_height_gain_m` in each cell's `rows_control.json`."),
         ]},
        {"name": "Why · stiffen the elbow",
         "gist": "**Stiffening only the elbow mid-episode brings the pickups back.** That pins the loss on the elbow during the lift and not on the grasp.",
         "story": [
             text("**Stiffening only the elbow mid-episode brings the pickups back.** To check the sag story I used a probe that swaps the elbow from soft to stiff partway through the approach and changes nothing else. If sag is the problem, the pickups should come back. They do, most of all for the run with all the data, which goes from the worst to the best. The control barely moves, because it never got to the cube in the first place."),
             fig(probe, "**Pickups out of 100 on soft servos, with the elbow left soft and with it stiffened at action 100.**"),
         ],
         "detail": [text("The probe is `swap_elbow` in each cell's `result.json`. It fires at action 100 on all 100 placements and swaps the elbow servo between its soft and stiff gains.")]},
        {"name": "Why · more data did worse",
         "gist": "**The run with all the data lifts lower, so more of its lifts land under the bar.** The likely reason is a mismatch in how the two stiff captures were recorded, and that also confounds the test result.",
         "story": [
             text("**The run with all the data lifts lower, so more of its lifts land under the bar.** It has the best approach of any run, and the fewest pickups on soft servos. The difference is a few millimetres of lift. The likely reason is boring: the stiff capture that test and control use stores a frame every 18 actions, and the others store one every 30. A policy that replans every 30 actions keeps asking about moments that capture never stored, and test ends up lifting a little higher than it was taught, which happens to push it over the bar. So part of test's score is luck with the line, and nobody ran the experiment that would separate the two."),
             {"kind": "table", "head": ["Capture", "Used for", "Stores a frame every"], "rows": [
                 ["cap2400", "whole demos on stiff servos, in test and control", f"{STRIDES['cap2400']} actions"],
                 ["cap4800", "the extra stiff demos in the all-data run", f"{STRIDES['cap4800']} actions"],
                 ["capture7200", "approach-only demos across servo strengths", f"{STRIDES['capture7200']} actions"]]},
         ],
         "detail": [text("The same mismatch is the analysis's explanation for the failed fourth prediction: at replanning every 30, test drops on stiff servos, mostly at the release. I confirmed the stored strides from the captures' manifests. The causal story is the automatic analysis's reading and has not been tested.")]},
        {"name": "Can I trust it?",
         "gist": "The comparison is matched and the rule was written first. But two captures were recorded differently, it is two seeds in simulation, and part of the analysis is unreviewed.",
         "story": [{"kind": "checks", "items": [
             {"text": "Test and control are matched on demonstrations, training steps and seeds. Only the servos of the approach-only episodes differ.", "ok": True},
             {"text": "The decision rule and the tolerance for getting there were written down before any run started.", "ok": True},
             {"text": "Every policy was scored on the same 100 unseen placements, on both scenes, at both replanning intervals.", "ok": True},
             {"text": "The stiff capture in test and control stores frames at a different spacing from the other two. That likely moved test's lift by a few millimetres, on a result decided by a few millimetres.", "ok": False},
             {"text": "Two seeds for test and control, one for everything else. Simulation only.", "ok": False},
             {"text": "The floor and ceiling trained on three times as many whole demonstrations as test and control.", "ok": False},
             {"text": "The grasp counts and the explanation of the mismatch come from the automatic analysis and are not reviewed. I recomputed the scores, lift heights, probe counts and stored strides.", "ok": False},
         ]}],
         "detail": []},
        {"name": "Takeaway",
         "gist": "A skill inherits where the skill under it puts the arm. It does not inherit the muscle it needs after the handoff.",
         "story": [text("A skill inherits where the skill under it puts the arm. It does not inherit the muscle it needs after the handoff. Cheap approach-only data is enough to teach reaching and grasping on soft servos, as long as whatever comes next does not itself depend on the servos. And look at the measurement behind a pass or fail: the all-data run looked like it could not grasp, when really it was lifting to a hair under the line.")],
         "detail": []},
        {"name": "What next",
         "gist": "Read experiment 59 at two lift bars, redo this with a lift high enough that sag cannot matter, and try cutting the demonstrations after the lift.",
         "story": [{"kind": "next", "items": [
             {"title": "Read experiment 59 at both a 15 mm and a 20 mm lift bar",
              "why": "It uses the same two captures at the same replanning interval, so a millimetre or two of lift could be misread as an effect of training order."},
             {"title": "Does the pick-up inherit the approach when the lift is 100 mm and the captures match?",
              "why": "With a high lift a sagging elbow still clears the bar easily, so this isolates whether pickups follow the approach without any soft-servo lift data."},
             {"title": "Does cutting demonstrations at the top of the lift fix soft-servo pickups?",
              "why": "Putting the grasp and lift into the broad cheap data tests directly whether that is all that is missing, while the carry and set-down stay narrow."},
         ]}],
         "detail": []},
        {"name": "How it ran",
         "gist": "Everything finished cleanly overnight, about fifteen GPU hours. The write-up was first drafted by the automatic analysis job.",
         "story": [
             {"kind": "listing", "text": "\n".join([f"{'stage':<{width}}result"] + [f"{name:<{width}}{state}" for name, state in stages])},
             text("Nothing went wrong in the queue. The first version of this write-up came from the automatic analysis job; this post was rewritten afterwards from the result files."),
         ],
         "detail": [
             {"kind": "command", "text": old["run"]["command"]},
             {"kind": "files", "files": old["run"]["files"] + [{"path": "notes/journal-writeups/58_post.py", "note": "builds this post from the result files"}]},
         ]},
    ],
}

path = Path(__file__).with_name("58.json")
writeup = json.loads(path.read_text())
writeup["post"] = post
path.write_text(json.dumps(writeup, indent=2, ensure_ascii=False) + "\n")
print(f"58: post written, {len(post['sections'])} sections")
