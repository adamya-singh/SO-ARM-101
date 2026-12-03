#!/usr/bin/env python3
"""Builds the post of experiment 59 (`post` in 59.json) from the run's own files.

Scores come from report.json. Lift heights come from each cell's rows_control.json and the elbow probe from each
cell's result.json. The input scaling comes from each run's stats.json, the held-out loss from the last line of
its heldout_curve.jsonl, and the stored frame stride from the two captures' manifests. The verdict on each
registered prediction is computed from report.json. Run it again after the files change:

    python notes/journal-writeups/59_post.py && python tools/journal_writeup.py check 59
"""
import glob
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments"
RUN = EXPERIMENTS / "training_order_20261127"
REFERENCE = EXPERIMENTS / "inherited_generalization_20261127"      # experiment 58: its test policy is the reference
SOFT, STIFF = "so101_servo", "so101"
SEEDS = (202, 101)

report = json.loads((RUN / "report.json").read_text())
S = report["summary"]
row = {r["policy"]: r for r in report["table"]}
MARGIN, FLOOR = report["margin"], report["floor"]
runs = lambda arm: [f"{'test' if arm == 'reference' else arm}_s{s}" for s in SEEDS]
score = lambda run, scene, key="successes": row[run][scene][key]
avg = lambda arm, scene, key="successes": S[arm][f"{scene}_{key}"]
both = lambda arm, scene, key="successes": " and ".join(str(score(r, scene, key)) for r in runs(arm))
three = lambda run, scene: " / ".join(str(score(run, scene, k)) for k in ("a", "pickups", "successes"))
f1 = lambda v: f"{v:.1f}"
for arm in S:                                                      # the summary is the mean of the two seeds
    for scene in (SOFT, STIFF):
        for key in ("a", "pickups", "successes"):
            assert abs(avg(arm, scene, key) - statistics.mean(score(r, scene, key) for r in runs(arm))) < 1e-9, (arm, scene, key)


def cell(run, scene=SOFT):
    return (REFERENCE if run.startswith("test_") else RUN) / "cells" / f"{run}_exec30__{scene}"


def rows(run, scene=SOFT):
    return json.loads((cell(run, scene) / "rows_control.json").read_text())


def lift_mm(run, scene=SOFT):
    """Median over the 100 placements of how high the cube got, in mm."""
    return round(statistics.median(1000 * r["max_height_gain_m"] for r in rows(run, scene)), 1) + 0.0      # + 0.0 turns -0.0 into 0.0


def rose(run, bar_mm, scene=SOFT):
    """Placements where the cube's highest point was at least bar_mm above the table."""
    return sum(1000 * r["max_height_gain_m"] >= bar_mm for r in rows(run, scene))


def elbow(run):
    return json.loads((cell(run) / "result.json").read_text())["metrics"]["swap_elbow"]


def clock_top(run):
    """99th percentile of the episode-progress input (state channel 6) in the scaling the run trained and ran under."""
    return json.loads((RUN / run / "stats.json").read_text())["state_q99"][6]


def last_loss(run):
    return json.loads((RUN / run / "heldout_curve.jsonl").read_text().splitlines()[-1])


def stride(capture):
    found = set()
    for path in glob.glob(str(EXPERIMENTS / capture / "*.json")):
        found.update(int(m) for m in re.findall(r'"frame_row_stride":\s*(\d+)', Path(path).read_text()))
    assert len(found) == 1, (capture, found)
    return found.pop()


for run in row:                                                    # the report agrees with the cells it was built from
    for scene in (SOFT, STIFF):
        assert score(run, scene) == sum(r["success"] for r in rows(run, scene)), (run, scene)
        assert score(run, scene, "pickups") == sum(r["pickup_completed"] for r in rows(run, scene)), (run, scene)

STRIDES = {"cap2400": stride("so101_benchmark_20261106/so101/cap2400"), "capture7200": stride("physics_v2_20261108/capture7200")}
old = json.loads(Path(__file__).with_name("59.json").read_text())
text = lambda t: {"kind": "text", "text": t}
fig = lambda figure, caption: {"kind": "figure", "figure": figure, "caption": caption}

# The registered decision and the four registered predictions, computed from the report.
assert report["decision"] == "ORDER HURTS" and report["decision_read_on"] == SOFT, report["decision"]
soft, stiff = (lambda arm: avg(arm, SOFT)), (lambda arm: avg(arm, STIFF))
verdict = lambda ok: "held" if ok else "failed"
p1 = verdict(soft("low_first") - soft("high_first") >= MARGIN)
p2 = verdict(soft("low_first") - soft("mixed") >= MARGIN)
p3 = verdict(all(stiff(a) >= 60 for a in ("low_first", "high_first", "mixed")))
p4_parts = (soft("low_then_high") <= soft("low_first") - 15, abs(stiff("low_then_high") - stiff("low_first")) <= MARGIN)
p4 = "held" if all(p4_parts) else "half" if any(p4_parts) else "failed"
results = [p1, p2, p3, p4]
count = lambda word: sum(r == word for r in results)
number_word = lambda n: ["None", "One", "Two", "Three", "Four"][n]
tally = ", ".join(f"{number_word(count(w)).lower()} {phrase}" for w, phrase in [("held", "held"), ("half", "half held"), ("failed", "failed")] if count(w))
tally = tally[0].upper() + tally[1:]

ARMS = [("reference", "reference: everything at once, twice as long", "grey"), ("mixed", "everything at once", "blue"), ("high_first", "pick-up first", "blue"),
        ("low_first", "approach first", "accent"), ("low_then_high", "approach, then pick-up only", "soft")]
PLAIN = {arm: label for arm, label, _ in ARMS} | {"reference": "reference"}
HALVES = {"low_first": ("A only", "A and B together"), "high_first": ("B only", "A and B together"), "mixed": ("A and B together", "A and B together"),
          "low_then_high": ("A only", "B only")}
ALL_RUNS = [(run, f"{PLAIN[arm]}, seed {s}") for arm in ("reference", "mixed", "high_first", "low_first", "low_then_high") for s, run in zip(SEEDS, runs(arm))]
TRAINED = [(run, label) for run, label in ALL_RUNS if not run.startswith("test_")]

scoreboard = {"type": "bars", "of": 100, "rows": [
    {"label": label, "value": soft(arm), "note": f"seeds: {both(arm, SOFT)}", "tone": tone, "strong": arm == "low_first"} for arm, label, tone in ARMS]}
forgetting = {"type": "bars", "of": 100, "rows": [
    {"label": f"{PLAIN[arm]}, seed {s}", "value": score(run, SOFT, "a"), "note": "", "tone": tone}
    for arm, tone in (("low_first", "accent"), ("low_then_high", "soft")) for s, run in zip(SEEDS, runs(arm))]}
funnel = {"type": "bars", "of": 100, "rows": [r for arm in ("mixed", "high_first", "low_first") for r in (
    {"label": f"{PLAIN[arm]}: got there", "value": avg(arm, SOFT, "a"), "note": "", "tone": "blue"},
    {"label": f"{PLAIN[arm]}: picked up", "value": avg(arm, SOFT, "pickups"), "note": "", "tone": "accent"},
    {"label": f"{PLAIN[arm]}: succeeded", "value": avg(arm, SOFT), "note": "", "tone": "good"})]}
SHORT = {"mixed": "at once", "high_first": "pick-up 1st", "low_first": "approach 1st", "low_then_high": "no replay"}
late = {"type": "columns", "x": "training order and seed", "log": True, "marks": [], "bars": [
    {"label": f"{SHORT[arm]}, {s}", "value": last_loss(run)["heldout_starts_180_270_360"], "tone": "bad" if HALVES[arm][0] == "A only" else "grey",
     "top": f"{last_loss(run)['heldout_starts_180_270_360']:.1e}"}
    for arm in ("mixed", "high_first", "low_first", "low_then_high") for s, run in zip(SEEDS, runs(arm))]}
clock_action = lambda run: round(clock_top(run) * 479)             # progress is the action index over 479
stuck = sorted({clock_action(r) for arm in ("low_first", "low_then_high") for r in runs(arm)} | {clock_action(f"first_a_s{s}") for s in SEEDS})
assert len(stuck) == 1 and stuck[0] < 250, stuck                 # 250 is where the approach-only demonstrations are cut
whole = sorted({clock_action(r) for arm in ("high_first", "mixed") for r in runs(arm)})
assert len(whole) == 1 and whole[0] > 400, whole
stages = [(s["name"], {"done": "ok"}.get(s["state"], s["state"]), s["note"]) for s in old["run"]["stages"]]
width = max(len(name) for name, _, _ in stages) + 2

post = {
    "title": "59. Is it more efficient to train the low skill first?",
    "tldr": "Not answered yet. By the rule I wrote down, order hurts: the policy that learned the approach first never finished a pick-up on soft servos. But that policy "
            "ran the second half of its training with a broken clock input, so it was not a fair test of order. What does stand is that training on everything at once "
            "for half the steps matches the long run.",
    "sections": [
        {"name": "Problem",
         "gist": "An earlier order test found no order effect, but its two skills did not depend on each other. Here the pick-up is built on the approach, so learning the "
                 "approach first might make the pick-up cheaper.",
         "story": [
             text("If a high skill is built on a low one, learning the low one first could make the high one cheaper to learn. Then a curriculum, a fixed order of what to "
                  "train first, is worth building. If not, only which data the policy sees matters, not when it sees it."),
             text("*How we know:* experiment 53 tested order and found no effect, but its two skills did not need each other. What I didn't know was whether order matters "
                  "when one skill is built on the other, like the pick-up on the approach."),
         ],
         "detail": []},
        {"name": "Experiment",
         "gist": "Same data as experiment 58, same number of steps, only the order changes: approach first, pick-up first, or everything at once. Every policy trains in "
                 "two halves, and the second half is the same for all three.",
         "story": [
             text("A policy is the network that maps the camera image and joint angles to joint commands. Ours is ACT (Action Chunking Transformer), which copies a "
                  "scripted teacher. I take experiment 58's data and change only the order. One data set is the approach only: demonstrations cut off just before the jaws "
                  "close, recorded on every servo strength from soft to stiff. The other is the whole pick-up and set-down, recorded on stiff servos only. Every policy "
                  "trains in two halves, and the second half starts from the first half's weights. Training is half as long as in experiment 58 on purpose, so it has not "
                  "levelled off. Then I score each one on soft servos, which is the simulation with the real arm's measured servos, where the elbow settles short of where "
                  "it is told to go."),
             text("*What we hope to learn:* if approach-first beats both other orders, order helps and a curriculum is worth building. If it falls behind "
                  "everything-at-once, order hurts. Otherwise there is no order effect. One extra policy learns the approach and then sees only whole pick-ups, to check "
                  "the finding from the toy (experiment 54) that an earlier skill is forgotten unless it keeps being replayed."),
         ],
         "detail": [
             {"kind": "table", "head": ["In this post", "Name in the files", "First half", "Second half"], "rows": [
                 [PLAIN[arm], arm + (" (extra, not in the decision)" if not S[arm]["in_decision"] else ""), *HALVES[arm]] for arm in ("low_first", "high_first", "mixed", "low_then_high")]
                 + [["reference", "test (experiment 58)", "A and B together, 40,000 steps in one run", ""]]},
             {"kind": "table", "head": ["", ""], "rows": [
                 ["Data A", "4,800 approach-only demonstrations, servo strength from soft to stiff"],
                 ["Data B", "2,400 whole demonstrations of 480 actions, stiff servos only"],
                 ["Training", "20,000 steps in two halves of 10,000; fresh learning-rate schedule for the second half"],
                 ["Seeds", "202 and 101 for every order"],
                 ["Headline", "successes of 100 unseen placements on the soft scene, replanning every 30 actions, mean of two seeds"],
                 ["Got there", f"jaws within {round(1000 * report['a_tolerance_m'])} mm of the teacher's closing pose at action 250 (A success in the files)"],
                 ["Picked up", "the cube held at least 20 mm up; a success is the whole pick, carry, set-down and retreat"],
                 ["Margin", f"a difference of {MARGIN} counts; smaller is noise"],
             ]},
             text(f"**Decision rule, written before the run.** Order helps if `low_first` is at least {MARGIN} above both `mixed` and `high_first`. Order hurts if "
                  f"`low_first` is at least {MARGIN} below `mixed`. Otherwise there is no order effect. If all three are under {FLOOR} on the soft scene, the rule is read "
                  "on the stiff scene."),
         ]},
        {"name": "Predictions",
         "gist": f"I wrote four predictions down before the run. {tally}. The half is hollow: both policies it compares scored nothing.",
         "story": [{"kind": "predictions", "items": [
             {"text": "On soft servos, approach-first beats pick-up-first by at least 10 successes of 100.", "result": p1},
             {"text": "On soft servos, approach-first beats everything-at-once by at least 10. I held this one weakly.", "result": p2},
             {"text": "All three orders keep at least 60 successes of 100 on stiff servos.", "result": p3},
             {"text": "Without replay, the extra policy lands at least 15 below approach-first on soft servos and within 10 of it on stiff servos.", "result": p4},
         ]}],
         "detail": [
             {"kind": "table", "head": ["Prediction", "Bar", "What came out (mean of two seeds)"], "rows": [
                 ["1", f"low_first at least {MARGIN} above high_first, soft", f"{f1(soft('low_first'))} against {f1(soft('high_first'))}"],
                 ["2", f"low_first at least {MARGIN} above mixed, soft", f"{f1(soft('low_first'))} against {f1(soft('mixed'))}"],
                 ["3", "all three at least 60, stiff", f"mixed {f1(stiff('mixed'))}, high_first {f1(stiff('high_first'))}, low_first {f1(stiff('low_first'))}"],
                 ["4, soft", "low_then_high at least 15 below low_first", f"{f1(soft('low_then_high'))} against {f1(soft('low_first'))}"],
                 ["4, stiff", f"low_then_high within {MARGIN} of low_first", f"{f1(stiff('low_then_high'))} against {f1(stiff('low_first'))}"],
             ]},
             text("The decision rule is not a prediction, so it is not in the list. It is in the Experiment section. The predictions are in `notes/training-order-20261127.md`."),
         ]},
        {"name": "Outcome",
         "gist": "By the rule I wrote down, order hurts: the policy that learned the approach first never succeeded on soft servos. The other two orders tie each other, and "
                 "they tie a run twice as long.",
         "story": [
             text("Order hurts, by the rule I wrote down. The policy that learned the approach first did not finish one pick-up on soft servos, with either seed:"),
             fig(scoreboard, f"**Successes out of 100 on soft servos, replanning every 30 actions, mean of two seeds.** A difference under {MARGIN} is noise."),
             text("The other two orders are inside the noise of each other, and of the reference that trained twice as long. So everything at once already gets there in "
                  "half the steps, and ordering bought nothing. But a clean zero next to scores like these is suspicious. It usually means something broke. So before "
                  "believing the verdict I looked at where the approach-first policy stops."),
             text("The extra policy answers its own question one step earlier. It scored nothing too, so I can't read forgetting off the successes. But count how often "
                  "the jaws get to the cube on soft servos, and the approach is simply gone once the approach-only data is dropped:"),
             fig(forgetting, "**How often the jaws got to the cube on soft servos, out of 100.** Same first half. The second half either keeps the approach-only data or drops it."),
         ],
         "detail": [
             {"kind": "table", "head": ["Policy", "Stiff: got there / picked up / success", "Soft: got there / picked up / success"],
              "rows": [[label, three(run, STIFF), three(run, SOFT)] for run, label in ALL_RUNS]},
             text("Each cell is out of 100 placements. Source: `report.json`, and I recounted pickups and successes from each cell's `rows_control.json`."),
             text(f"**Did ordering buy half the training?** The registered reading was: yes, if `low_first` at 20,000 steps is within {MARGIN} of the reference at 40,000 "
                  f"while `mixed` is not. It came out the other way round. On soft servos `mixed` is at {f1(soft('mixed'))} against the reference's "
                  f"{f1(soft('reference'))}, and `low_first` is at {f1(soft('low_first'))}."),
             {"kind": "table", "head": ["Soft servos", "Cube rose 15 mm", "Cube rose 20 mm", "Picked up"],
              "rows": [[label, str(rose(run, 15)), str(rose(run, 20)), str(score(run, SOFT, "pickups"))] for run, label in ALL_RUNS]},
             text("Experiment 58 asked for this one to be read at two lift heights, because a soft elbow leaves many lifts just under the 20 mm that counts as a pickup. "
                  "The first two columns count placements by the highest point the cube reached, which is looser than a pickup. The approach-first zero does not depend "
                  "on which height I pick. Source: `max_height_gain_m` in `rows_control.json`."),
         ]},
        {"name": "Why · it gets there, then stops",
         "gist": "**The approach-first policy gets to the cube about as often as the others. Then it almost never picks it up.** Stiffening the elbow does not bring the "
                 "pickups back, so this is not the sagging lift of experiment 58.",
         "story": [
             text("**The approach-first policy gets to the cube about as often as the others. Then it almost never picks it up.** So it did learn the approach. Everything "
                  "it loses, it loses after the jaws arrive:"),
             fig(funnel, "**Soft servos, mean of two seeds, out of 100: got to the cube, picked it up, finished the task.**"),
             text("In experiment 58 the lost pickups were a soft elbow sagging during the lift, and they came back when I stiffened only the elbow partway through the "
                  "episode. I ran the same probe here. For the other two orders the pickups come back. For approach-first they don't, and the cube barely leaves the "
                  "table. So this is something else."),
         ],
         "detail": [
             {"kind": "table", "head": ["Soft servos", "Pickups, elbow left soft", "Pickups, elbow stiffened", "Median lift"],
              "rows": [[label, str(elbow(run)["control_pickups"]), str(elbow(run)["probe_pickups"]), f"{lift_mm(run)} mm"] for run, label in ALL_RUNS]},
             text("The probe is `swap_elbow` in each soft-scene cell's `result.json`. It fires at action 100 on all 100 placements and switches the elbow servo from its "
                  "soft gain to its stiff one. The lift is the median over 100 placements of `max_height_gain_m` in `rows_control.json`."),
         ]},
        {"name": "Why · the clock stops",
         "gist": "**Both policies that started on approach-only data ran their second half with a clock that stops where the approach ends.** After that they cannot tell "
                 "how far into the episode they are. I have not rerun it fixed, so I can't say it is the whole reason.",
         "story": [
             text("**The clock stops where the approach ends.** Along with the image and the joint angles, the policy gets one number that says how far through the "
                  "episode it is. Think of it as a clock. Every training run rescales its inputs to the range it saw in its own data, and anything past that range is "
                  "pinned to the edge. The approach-only first half only ever saw the first half of the clock. The second half started from those weights and kept that "
                  "scaling. So through the grasp, the lift, the carry and the release, the clock shows the same top value. It is like a watch that stops at noon: the "
                  "morning goes fine, and then every hour of the afternoon looks the same."),
             text("The training loss shows it. On the first move down to the cube, all four orders end level. On the later parts of the episode, the two that started on "
                  "approach-only data end far worse:"),
             fig(late, "**Loss on held-out placements for the later parts of the episode, at the end of training (log scale, lower is better).** Red is the two orders that "
                       "started on approach-only data."),
             text("That is a flaw in how I chained the two halves, not an effect of order. What I have not done is rerun the second half with the clock fixed, so I can't "
                  "yet say it explains all of the collapse."),
         ],
         "detail": [
             {"kind": "table", "head": ["Run", "Top of the clock in its input scaling", "Loss, first move down", "Loss, later parts"],
              "rows": [[label, f"{clock_top(run):.3f} (action {clock_action(run)} of 479)", f"{last_loss(run)['heldout_start_90']:.2e}",
                        f"{last_loss(run)['heldout_starts_180_270_360']:.2e}"]
                       for run, label in [(f"first_a_s{s}", f"first half, approach only, seed {s}") for s in SEEDS] + TRAINED]},
             text("The clock is episode progress: the action index divided by 479. The top of the clock is the 99th percentile of that input in the run's `stats.json`. "
                  "The losses are the last line of each run's `heldout_curve.jsonl`: ten held-out placements on stiff servos, for the chunk of actions starting at action "
                  "90, and averaged over the chunks starting at 180, 270 and 360."),
             text("Where it happens in the code: `tools/vla_finetune.py` keeps the statistics stored in the checkpoint given to `--init-checkpoint`, and "
                  "`QuantileStats.norm_state` in `src/so_arm101_v2/learning/pi05.py` clips every state input to the range those statistics describe."),
         ]},
        {"name": "Can I trust it?",
         "gist": "The scores are right and the rule was written first. The verdict is not safe: the approach-first policy had the stopped clock, the two data sets were "
                 "stored at different spacings, and it is two seeds in simulation.",
         "story": [{"kind": "checks", "items": [
             {"text": "The three orders in the decision share the data, the two learning-rate schedules and the second half. They differ only in what the first half saw.", "ok": True},
             {"text": "The decision rule, the margin and the four predictions were written in the note before any run.", "ok": True},
             {"text": "Every policy and the reference were scored on the same 100 unseen placements on both scenes. I recounted pickups and successes from the cells and "
                      "they match the report.", "ok": True},
             {"text": "The two policies that started on approach-only data ran their second half with the first half's input scaling, so their clock input is pinned from "
                      f"action {stuck[0]} on. Everything they do after the approach is confounded by that. The verdict of order hurts is not a fair reading of order.", "ok": False},
             {"text": "Two seeds per order. That gives a standard error of about 5 on a difference, so the margin of 10 is about two standard errors.", "ok": False},
             {"text": "Simulation only.", "ok": False},
             {"text": f"The stiff whole demonstrations come from a capture stored every {STRIDES['cap2400']} actions, and the approach-only data is stored every "
                      f"{STRIDES['capture7200']}. It is the same mismatch that confounds experiment 58. A redo on matched captures at three seeds is queued as experiment 71.",
              "ok": False},
             {"text": "One training length. Everything-at-once already matches the long reference there, so no order had room left to show a gain.", "ok": False},
             {"text": "The reference trained in one run with one schedule, so it is a guide and not a matched arm.", "ok": False},
             {"text": "The Results section of the note was written by the automatic analysis job and is not reviewed. I confirmed its scores, input-scaling values, held-out "
                      "losses, lift heights and elbow-probe counts from the files.", "ok": False},
             {"text": "Not confirmed from that section: its reading of the per-step traces (one seed reopening its jaws, the other never letting go), its grasp and "
                      "clean-hold counts, and its claim that two moments of the episode look alike to the policy. That the stopped clock is the cause is untested.", "ok": False},
         ]}],
         "detail": []},
        {"name": "Takeaway",
         "gist": "A clean zero is a bug until proven otherwise. The order question is still open. What I can keep is that training on everything at once loses nothing.",
         "story": [text("A clean zero is a bug until proven otherwise. The rule I registered says order hurts, and I am not going to act on it, because the policy that lost "
                        "was handicapped by my pipeline and not by its order. What I can keep: everything at once is a safe default, starting on the narrow data costs "
                        "little as long as the broad data comes in later, and dropping the broad data forgets the approach. The lesson for other projects: when you chain "
                        "two training stages, check that everything the first stage froze, like the input scaling here, still fits the second stage's data.")],
         "detail": []},
        {"name": "What next",
         "gist": "Redo it on matched captures at three seeds (experiment 65), rerun the approach-first second half with the clock fixed, and look for an order effect "
                 "earlier in training.",
         "story": [{"kind": "next", "items": [
             {"title": "With matched captures and three seeds, is it more efficient to train the low skill first? (experiment 65)",
              "why": "Queued as experiment 71. Both data sets stored at the same spacing and three seeds per order, so the mismatch shared with experiment 58 is out. The "
                     "trainer still keeps the first half's input scaling, so unless that is changed first the redo repeats the stopped clock and the same zero."},
             {"title": "Does the approach-first policy finish the pick-up once its clock covers the whole episode?",
              "why": "Rerun only the two approach-first second halves with input scaling computed on the second half's own data. It is the direct test of whether the "
                     "stopped clock is the whole reason for the zero."},
             {"title": "Does an order effect show earlier in training?",
              "why": "At this length everything-at-once already matches the reference that trained twice as long, so no order could have shown a gain. Scores at shorter "
                     "budgets would leave room for one."},
         ]}],
         "detail": []},
        {"name": "How it ran",
         "gist": "Every training and scoring job finished cleanly on Nov 28. The automatic analysis job wrote the note's results section but no write-up, so I wrote this "
                 "one from the result files.",
         "story": [
             {"kind": "listing", "text": "\n".join([f"{'stage':<{width}}{'result':<9}note"] + [f"{name:<{width}}{state:<9}{note}".rstrip() for name, state, note in stages])},
             text("Nothing went wrong in training or scoring. The analysis job at the end hit a request timeout, appended its results section to the note, and stopped "
                  "without a write-up. That section is marked not reviewed. This post is built from the result files by `59_post.py`."),
         ],
         "detail": [
             text(old["run"]["line"]),
             {"kind": "command", "text": old["run"]["command"]},
             {"kind": "files", "files": [f for f in old["run"]["files"] if "59_post.py" not in f["path"]]
              + [{"path": "notes/journal-writeups/59_post.py", "note": "builds this post from the result files"}]},
         ]},
    ],
}

path = Path(__file__).with_name("59.json")
writeup = json.loads(path.read_text())
writeup["post"] = post
path.write_text(json.dumps(writeup, indent=2, ensure_ascii=False) + "\n")
print(f"59: post written, {len(post['sections'])} sections")
