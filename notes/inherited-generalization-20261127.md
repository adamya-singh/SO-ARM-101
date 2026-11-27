# Is generalization inherited? One clean test (2026-11-27)

Experiment 58. Queue: `simulation_code/queue_inherited_generalization_20261127.sh`. Results folder:
`artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/inherited_generalization_20261127` (`report.json`).
Everything in this section was written before any run started.

## The hypothesis

A skill built on top of another skill works everywhere the skill underneath it works, including places the top skill
was never trained:

    success of B at x  =  c x success of A at x        (c = how good B is where it was trained; it does not depend on x)

If this holds, the training rule is: collect broad, cheap data for the low skill and narrow, expensive data for the
high skill. If it fails, the high skill needs its own broad data and the rule buys nothing.

## The test

- **Where "x" varies: servo strength.** The stiff scene (`so101`) is the stock SO-101 model. The soft scene
  (`so101_servo`) has the measured servos of the real arm (the elbow settles short of its target).
- **Skill A, cheap:** bring the open jaws around the cube. This is actions 0 to 249 of a demonstration; action 250 is
  the row just before the jaws close on the cube (`probes.CLOSURE_STEP`).
- **Skill B, expensive:** the whole pick, carry and set-down (480 actions).
- **The test policy** is one ACT (Action Chunking Transformer, the image-to-joint-commands network of the tuned
  baseline) trained on whole demonstrations from stiff servos only and on cut-off demonstrations (A only) from the
  physics-v2 capture, where the servo strength is drawn per episode from soft to stiff. It never sees a grasp, a lift
  or a set-down on anything but stiff servos.
- **Cut-off demonstrations** (`vla_finetune.py --cut-actions`, `CaptureSource.cut_action`): no training sample starts
  at or after action 250, and the steps of a 90-action chunk that fall at or after 250 are left out of the loss.
  Without that mask the loader repeats the last command, which would teach "stop at the cube".

| Policy | Whole demonstrations (B) | Approach-only (A) | Seeds |
|---|---|---|---|
| floor (exists: baseline ACT) | 7,200 stiff | none | 202 |
| control | 2,400 stiff (`cap2400`) | 4,800 stiff (`cap4800`) | 202, 101 |
| **test** | 2,400 stiff (`cap2400`) | 4,800 across strengths (first 4,800 of physics v2) | 202, 101 |
| test_all (extra, not in the decision) | 7,200 stiff | 7,143 across strengths | 202 |
| ceiling (exists: physics-v2 ACT) | 7,143 across strengths | none | 202 |

Test and control differ in one thing only: which servos the approach-only data came from. Same amount of data, same
frames per episode (a frame every 30 actions), 40,000 steps at batch 128, same settings as the two existing policies.
The control answers "is it the breadth, or just more approach data?".

## What is measured

Every policy runs the 100 probe placements (suite seed 31, used by no training set) on both scenes, replanning every
30 and every 90 actions (`tools/feature_probes.py run`, the unprobed control episode; the `swap_elbow` probe runs too
and is reported, not judged). `tools/inherited_generalization_report.py` reads:

- **A success:** the jaw-to-cube offset at action 250 is within 10 mm of the scripted teacher's offset on the same
  placement and scene. On the existing cells 10 mm separates well: pickups follow in 91 to 99 percent of A successes
  and in 0 to 30 percent of A failures, on every policy that works.
- **Pickups** (strict pickup completed) and **successes** (the whole task), of 100.
- **c** = pickups / A successes on the stiff scene, and the prediction c x (A successes on the soft scene).

Anchors measured before the run (replan every 30 / every 90):

| Policy | Stiff: A, pickups, successes | Soft: A, pickups, successes |
|---|---|---|
| floor, every 30 | 90, 87, 87 | 1, 0, 0 |
| floor, every 90 | 91, 87, 87 | 63, 20, 18 |
| ceiling, every 30 | 72, 67, 60 | 90, 82, 76 |
| ceiling, every 90 | 72, 73, 66 | 65, 63, 58 |

## Decision rule (registered)

On the soft scene, replanning every 30, successes of 100, mean of the two seeds:

- **Supported:** test at least 38 (half of the ceiling's 76) and control under 20.
- **Refuted:** test under 20.
- **Partial:** anything else. Then pickups and successes are read separately: the carry and the set-down also happen
  on a soft servo, and may not inherit from the approach.

Registered predictions:

1. Test A successes on the soft scene are at least 60 of 100 (the approach itself learns the soft servo from cut-off
   data), and control A successes are under 20.
2. Test pickups on the soft scene are within 15 of c x A (the hypothesis in numbers).
3. Test successes on the soft scene at least 38; control under 20 (the decision rule).
4. Test on the stiff scene keeps at least 70 successes (adding cut-off data does not break the trained case).
5. test_all scores at least as high as test on the soft scene.

## A warning already in the anchors

The floor policy replanning every 90 gets its jaws to the right place on the soft scene in 63 placements and picks
the cube up in only 20 (c x A would be 60). So for a policy that never saw a soft servo at all, reaching the place was
not enough: the grasp and lift themselves went wrong on the soft servo. The test policy differs (it has seen soft
servos, in the approach), but this says "partial" is a live outcome, and that P(pickup | A success) on the soft scene
is the number to read first.

## Why a positive result would matter

Approach-only data needs no successful grasp. It could be collected on the real arm safely (the arm only moves to the
cube), while grasp demonstrations stay in simulation.
