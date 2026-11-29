# Joint-zero error on the true start pose (2026-11-29)

**Question.** If the arm's joint zeros are a few degrees wrong, and every episode starts by driving the *readings*
to the recorded start pose (as the physical runner does), do the existing policies still pick the cube up?

## Why experiment 51 did not answer this

Experiment 51 drew a random offset for each arm joint in every episode (uniform within 3 degrees) and added it to
the joint readings the policy sees and took it off the commands the policy sends. The arm itself still started in
exactly the true reset pose. The policies move relative to what they read, so the offset cancelled and the true
motion was the same. That tested "the readings are biased" and found it harmless (pooled, 60 rollouts per arm:
base 34 with offsets against 35 without).

The real arm is different. The runner starts an episode by moving until the readings equal the recorded start pose.
If the zeros are wrong, the readings match and the true pose does not: the whole arm, wrist camera included, starts
a few degrees away from anything in training and stays shifted through the survey move and the reach. A policy that
maps "what the camera sees from the survey pose" to "how far to move each joint" then reaches from the wrong place.
Over a 200 mm reach, 4 degrees is about 14 mm; the live misses of the high-lift ACT (7 carries, 6 misses in 17 runs)
ended about 12 mm high and short. That size match is geometry, not a measurement.

## What was built

- `PhysicsRegime.joint_offset_pose` (`src/so_arm101_v2/contracts/physics.py`). With it, after the reset has settled,
  the arm is placed at reset pose minus the offset, so its readings equal the reset pose. The command gate then works
  on the readings, as the runner's does, and only the actuators get the true frame
  (`MujocoTaskAdapter._shift_start_pose`, `apply_policy_command`). Regimes without it keep their identity.
- Three regimes, each `real_like_v1` plus this: `real_like_zero_shift_1p5deg_v1`, `real_like_zero_shift_3deg_v1`,
  `real_like_zero_shift_5deg_v1`. The offset is still random per episode and per joint (uniform within the bound).
  The same episode seed draws the same direction in all three, scaled, and the same direction as
  `real_like_offset_v1`, so every rollout is paired with its no-shift and readings-only twins.
- Tests in `tests/test_physics_randomization.py`.

## The scripted teacher from a shifted start (CPU check, done before queueing)

The teacher plans from the true state, so it shows whether a shifted start is physically workable. Held-out suite,
high-lift scene, 30 rollouts each: no shift 27, readings only 27, 1.5 degrees 27, 3 degrees 26, 5 degrees 23. Its
new failures are command-bound holds: the gate reads the shifted frame and refuses commands the true arm could do,
which the real runner would also do. These are the ceilings for the cells below.

## The run (evaluation only, nothing is trained)

Nine existing checkpoints, replanning every 30 actions, 30 rollouts per cell (10 unseen placements, 3 draws each),
under the three new regimes: 27 evaluations.

- The live policy: the high-lift ACT (`experiments/high_lift_20261112/act_ft`), on its own scene.
- Experiment 51's eight: base, off (trained with readings-only offsets), prev (previous commands as input), offprev,
  seeds 202 and 101, on the slow-release scene.

Controls already on disk, same placements and same draws: each policy under `real_like_v1` (no offset) and
`real_like_offset_v1` (readings only).

| control, pickups of 30 | no offset | readings only |
|---|---|---|
| high-lift ACT | 20 | 19 |
| experiment 51's eight, pooled of 240 | 153 | 155 |

Read on **pickups** (the cube was lifted), not on full successes: the high-lift ACT's successes are held down by
gripper-release limiter frames (8 of 30 with 20 pickups), which is a different problem.

## Decision rule (written before the run)

For the high-lift ACT, pickups of 30 against its 20 without an offset:

- **The zero error hurts**: 14 or fewer at 3 degrees, and no more at 5 degrees than at 3.
- **It does not**: 17 or more at both 3 and 5 degrees. Then the live misses need another cause.
- Anything else is unclear, and the pooled eight decide: hurts if 129 or fewer of 240 at 3 degrees (153 without).

If it hurts, the next experiment is to retrain with this randomization (start pose shifted, 3 degrees or what the
bubble-level check, experiment 69, measures) and see whether the policy learns to cope from the image.

## Design and cost

Nothing was cut for time. 27 evaluations of about two minutes each, queued ahead of the redo queue (experiments 60
to 62), which they delay by about an hour and a quarter. Limits: simulation only; 30 rollouts per cell, so one cell
is good to about 5 pickups and the paired draws carry the comparison; the offset is random in direction, while the
real arm has one fixed (unknown) error; the camera mount itself is not shifted separately.

Predictions: `notes/zero-shift-20261129-predictions.json`. Queue: `simulation_code/queue_zero_shift_20261129.sh`.
Results: `artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/zero_shift_20261129/report.json`.
