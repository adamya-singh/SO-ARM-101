# Is it more efficient to train the low skill first? (2026-11-27)

Experiment 59. Queue: `simulation_code/queue_training_order_20261127.sh`. Results folder:
`artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/training_order_20261127` (`report.json`).
It grows out of experiment 58 (`notes/inherited-generalization-20261127.md`) and uses exactly its data.
Everything in this section was written before any run started.

## The question

Experiment 58 asks whether a high skill inherits the reach of the low skill under it. This one asks the training
question that follows: with the same data and the same number of training steps, does a policy get further when it
learns the low skill first and the high skill on top of it, than when it learns them in the other order or all at
once?

An earlier order test (experiment 52, `notes/recursive-generalization-20261119.md`) found no order effect, but its two
skills (following a moved square, coping with a soft elbow) did not depend on each other. Here the high skill is built
on the low one, which is the case the idea is about.

## The setup

Same two data sets as the test policy of experiment 58:

- **Low skill, broad (A data):** 4,800 approach-only demonstrations (actions 0 to 249, cut off before the jaws close)
  from the physics-v2 capture, where servo strength is drawn per episode from soft to stiff.
- **High skill, narrow (B data):** 2,400 whole demonstrations (480 actions) on stiff servos only.

Every arm is one ACT (Action Chunking Transformer, the image-to-joint-commands network of the tuned baseline) trained
for 20,000 steps in two halves of 10,000. The second half starts from the first half's weights
(`vla_finetune.py --init-checkpoint`), with a fresh learning-rate schedule. Half the 40,000 steps of experiment 58 on
purpose: a difference in efficiency shows before training has levelled off, not after.

| Arm | First 10,000 steps | Second 10,000 steps | Seeds |
|---|---|---|---|
| **low_first** | A data only | A + B together | 202, 101 |
| high_first | B data only | A + B together | 202, 101 |
| mixed | A + B together | A + B together | 202, 101 |
| low_then_high (extra, not in the decision) | A data only | B data only | 202, 101 |
| reference (exists after experiment 58: `test`) | A + B together, 40,000 steps in one run | | 202, 101 |

The three arms in the decision have the same data, the same two learning-rate schedules and the same second half. They
differ only in what the first half saw. `mixed` restarts its schedule at 10,000 like the others, so the restart is not
a difference between arms.

`low_then_high` drops the A data in the second half. The toy experiments (`notes/rg-toy-20261122.md`) said a ladder
only holds when the old stage is replayed; this arm shows whether the soft-servo approach survives 10,000 steps of
stiff-only training, or is forgotten.

## What is measured

As in experiment 58: the 100 probe placements (suite seed 31, used by no training set) on the stiff scene (`so101`)
and the measured soft-servo scene (`so101_servo`), replanning every 30 actions, the unprobed control episode only.
`tools/training_order_report.py` reads A successes (jaws within 10 mm of the teacher's closing pose at action 250),
pickups and successes, of 100.

## Decision rule (registered)

The number: successes of 100 on the soft scene, replanning every 30, mean of the two seeds. Margin 10 (the margin of
experiment 52; two seeds of 100 placements have a standard error of about 5 on a difference).

- **Order helps:** low_first is at least 10 above mixed and at least 10 above high_first.
- **Order hurts:** low_first is at least 10 below mixed.
- **No order effect:** anything else.
- **If all three arms score under 20 on the soft scene** (which is what happens if experiment 58 comes out refuted),
  the same rule is read on the stiff-scene successes instead, and the report says so.

"More efficient" in one number: if low_first at 20,000 steps is within 10 of the reference at 40,000 steps while mixed
at 20,000 is not, ordering bought about half the training.

Registered predictions:

1. low_first beats high_first by at least 10 on the soft scene (order matters when the high skill sits on the low one).
2. low_first beats mixed by at least 10 on the soft scene. I hold this one weakly: experiment 52 saw no order effect,
   and the second half is the same for both.
3. All three decision arms keep at least 60 successes on the stiff scene.
4. low_then_high loses the soft scene: at least 15 below low_first there (the soft-servo approach is forgotten without
   replay), while staying within 10 of low_first on the stiff scene.

## What each outcome would mean

- Order helps: a curriculum is worth building, low skills first, and the cheap broad data should be spent before the
  expensive narrow data.
- No order effect: what matters is which data the policy sees, not when. The training rule from experiment 58 (broad
  cheap data for the low skill) would still stand if 58 is supported; it would just not need a schedule.
- Order hurts: mixing from the start is the safer default.
