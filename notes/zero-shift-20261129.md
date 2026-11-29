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
bubble-level check, experiment 70, measures) and see whether the policy learns to cope from the image.

## Design and cost

Nothing was cut for time. 27 evaluations of about two minutes each, queued ahead of the redo queue (experiments 61
to 63), which they delay by about an hour and a quarter. Limits: simulation only; 30 rollouts per cell, so one cell
is good to about 5 pickups and the paired draws carry the comparison; the offset is random in direction, while the
real arm has one fixed (unknown) error; the camera mount itself is not shifted separately.

Predictions: `notes/zero-shift-20261129-predictions.json`. Queue: `simulation_code/queue_zero_shift_20261129.sh`.
Results: `artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/zero_shift_20261129/report.json`.

## Correction (2026-11-29): the first scoring was wrong

The first run's pickup counts (`evals/`, `report.json`) must not be quoted as the answer. The start-pose shift moved
the command gate onto the readings, but the scorer's own shoulder-floor check (`MujocoTaskAdapter.measurement()`)
stayed in the true frame. The start pose is only about 1 unit above that floor. So whenever the drawn offset put the
true shoulder below it, the episode was flagged at step 1 and could never count as a pickup, whatever the arm did
afterwards. That is 6 of the 30 draws at 3 degrees and 11 of 30 at 5.

Checked on the result files, for both `lift_act_ft` and `base_s202`: in those episodes no pickup was counted, yet the
cube was raised 20 mm or more in 4 of the 6 at 3 degrees and in 5 of the 11 at 5 degrees. OpenClaw's analysis below
found this first and re-scored the episodes from the telemetry; its re-scored figures have not been re-derived by me.

What changes: the floor check now uses the readings under `joint_offset_pose`, as the gate does. The same 27
evaluations are run again into `evals_floorfix/`, with the report in `report_floorfix.json`
(`simulation_code/queue_zero_shift_20261129.sh --rerun`). The first results stay where they are, in `evals/` and
`report.json`, for the record. The decision rule and the four predictions are unchanged and are read on the rerun.

The scripted teacher's ceiling, re-measured with the fixed check (30 rollouts each): no shift 27, readings only 27,
1.5 degrees 27, 3 degrees 27, 5 degrees 26 (it was 27 / 26 / 23 with the wrong check).

<!-- written by OpenClaw from the queue's files, 20261129T033057; not reviewed -->
## Results (2026-11-29)

Experiment 60 (task-spooler jobs `513` to `541`, all finished with exit code `0` in `55.0` minutes; summary in `artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/zero_shift_20261129/report.json`) tested whether existing **Action Chunking with Transformers (ACT)** policies (`51.6M` parameters) still pick up the `20 mm` bench cube when the arm's **joint zeros** (the reference angle where each joint encoder reports zero) are off by up to `1.5`, `3.0`, or `5.0` degrees and every episode starts where the **readings** equal the recorded start pose (`joint_offset_pose = True`).

Definitions for a new reader:
- A **policy** is the neural network that maps a `256 x 256` RGB wrist-camera image and a **state** vector (the six normalized joint readings, where `1.0` ACT unit equals `pi` radians or `180` degrees and `100` physical servo units, plus episode progress `action_index / 479`, and for `prev` / `offprev` the last `3` commands relative to current joints) to a **chunk** of `90` future joint commands.
- **Replanning every 30 actions** (`execute 30`) means running the first `30` commands of each `90`-action chunk (`1.0 s` at `30 Hz`) before reading a new camera image and planning again.
- A **rollout** is one closed-loop simulation episode (`480` actions, `16.0 s`). Each cell ("of `30`") runs the `10` unseen **held-out placements** (`suite seed 8`) with `3` independent physics draws (`EVAL_PHYSICS_SEED = 8`, `EVAL_PHYSICS_STREAM = 7`).
- **Real-like physics** (`real_like_v1`) uses the measured soft-servo model (`so101_servo`, where the elbow proportional gain is `kp = 6.481` instead of `50.0`), `50 ms` command latency, `0.3` physical units of Gaussian sensor noise, and an `8 g` cube.
- **Readings-only offsets** (`real_like_offset_v1`, Experiment 51) draw a per-episode, per-joint uniform offset in `[-3.0, +3.0]` degrees on the five arm joints, add it to the joint readings the policy sees, and subtract it from the commands sent to the actuators, while leaving the arm at the **true** reset pose at step `0`.
- **Shifted-start-pose regimes** (`real_like_zero_shift_1p5deg_v1`, `real_like_zero_shift_3deg_v1`, `real_like_zero_shift_5deg_v1`) draw the exact same per-episode random offset direction (scaled to `1.5`, `3.0`, and `5.0` degrees), place the arm at step `0` at `reset_pose - offset` (`MujocoTaskAdapter._shift_start_pose` in `src/so_arm101_v2/simulation/adapter.py`) so its **readings** equal the reset pose while the true arm and wrist camera start shifted, and evaluate the command gate (`bench_hold_decision`) on the readings (`gate_on_readings = True` in `apply_policy_command`).
- A **pickup** (`pickup_completed` in `src/so_arm101_v2/contracts/pick_place.py`) requires holding the cube in a **strict bilateral grasp** (both jaw pads pressing opposing interior cube faces with at least `0.1 N` and `4.0 mm` edge clearance) at least `20.0 mm` above the table for `30` consecutive frames (`1.0 s`) with **no prior or concurrent safety invalidation** (`unsafe_contact`, `command_bound_violation`, `delta_limiter_activated`, or `nonfinite_command`).
- A **full success** (`success` and not `invalidated`) requires a completed pickup, setting the cube down at rest inside the `50.8 mm` target square (`2.0 mm` inside its edges) for `10` frames with the gripper opened to at least `0.75` ACT units, retreating the jaws at least `40.0 mm`, and zero safety frames across the entire `480`-action episode.
- **Closure error** (`src/so_arm101_v2/simulation/closure.py`) measures the true 3D jaw midpoint (via forward kinematics on the true MuJoCo joint angles `robot_qpos`) relative to the cube's initial position at action `250` (just before jaw closure), compared against the working fixed-square reference policy (`ytn3eygr`): **lateral error** (`lat`) is the horizontal distance in the jaw frame (grasp tolerance `<= 8.0 mm`), and **vertical gap** (`dz`) is the height difference from the reference closure height (`32.59 mm` above the cube center; a rollout with `dz > 6.0 mm` is flagged **not descended**, and **within tolerance** requires both `lat <= 8.0 mm` and `dz <= 6.0 mm`).

The decision that hinges on this experiment is whether joint-zero errors on the start pose hurt the existing ACT policies enough to explain the live misses on the physical arm and justify retraining with start-pose shift randomization (planned Experiment 75, after the physical bubble-level check in Experiment 70).

---

### 1. Headline matrix and the pre-registered decision rule (`report.json`)

Every number below is copied directly from `artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/zero_shift_20261129/report.json` and the per-cell `result.json` files. Each cell shows **pickups** out of `30` (`pickup_completed`), with full **successes** in parentheses.

| Policy / group | Scene | Role | `real_like_v1` (no offset, baseline) | `real_like_offset_v1` (readings only, 3 deg, baseline) | `zero_shift_1p5deg_v1` (ours, 1.5 deg) | `zero_shift_3deg_v1` (ours, 3 deg) | `zero_shift_5deg_v1` (ours, 5 deg) |
|---|---|---|---|---|---|---|---|
| `teacher` (scripted ceiling, of 30) | `lift100` | baseline | 27 | 27 | 27 | 26 | 23 |
| **`lift_act_ft` (live high-lift ACT, of 30)** | `lift100` | **ours** | **20 (8)** | **19 (7)** | **20 (8)** | **16 (5)** | **11 (2)** |
| `base_s202` (of 30) | `lift100_rel30` | ours | 18 (17) | 17 (15) | 19 (17) | 16 (15) | 11 (11) |
| `base_s101` (of 30) | `lift100_rel30` | ours | 18 (18) | 20 (19) | 21 (18) | 16 (15) | 11 (9) |
| `off_s202` (readings-offset trained, of 30) | `lift100_rel30` | ours | 17 (15) | 17 (14) | 16 (14) | 15 (14) | 12 (11) |
| `off_s101` (readings-offset trained, of 30) | `lift100_rel30` | ours | 21 (19) | 18 (16) | 17 (15) | 14 (12) | 13 (12) |
| `prev_s202` (3 prev commands, of 30) | `lift100_rel30` | ours | 19 (13) | 19 (14) | 21 (16) | 17 (12) | 9 (9) |
| `prev_s101` (3 prev commands, of 30) | `lift100_rel30` | ours | 22 (17) | 23 (19) | 23 (19) | 18 (13) | 12 (11) |
| `offprev_s202` (both, of 30) | `lift100_rel30` | ours | 20 (15) | 21 (18) | 21 (16) | 15 (11) | 12 (9) |
| `offprev_s101` (both, of 30) | `lift100_rel30` | ours | 18 (13) | 20 (16) | 21 (17) | 15 (11) | 15 (13) |
| `base` summed (2 seeds, of 60) | `lift100_rel30` | baseline / ours | 36 (35) | 37 (34) | 40 (35) | 32 (30) | 22 (20) |
| `off` summed (2 seeds, of 60) | `lift100_rel30` | ours | 38 (34) | 35 (30) | 33 (29) | 29 (26) | 25 (23) |
| `prev` summed (2 seeds, of 60) | `lift100_rel30` | ours | 41 (30) | 42 (33) | 44 (35) | 35 (25) | 21 (20) |
| `offprev` summed (2 seeds, of 60) | `lift100_rel30` | ours | 38 (28) | 41 (34) | 42 (33) | 30 (22) | 27 (22) |
| **Experiment 51 pooled (8 policies, of 240)** | `lift100_rel30` | **ours** | **153 (127)** | **155 (131)** | **159 (132)** | **126 (103)** | **95 (85)** |

Paired rollout transitions against each policy's no-offset twin (`real_like_v1`, from `report.json` `paired_vs_no_offset`):

| Regime compared with `real_like_v1` | `lift_act_ft` lost (of 30) | `lift_act_ft` gained (of 30) | `lift_act_ft` net | Exp 51 pooled lost (of 240) | Exp 51 pooled gained (of 240) | Exp 51 pooled net |
|---|---|---|---|---|---|---|
| `real_like_offset_v1` (readings only, 3 deg, baseline) | 2 | 1 | -1 | 13 | 15 | +2 |
| `real_like_zero_shift_1p5deg_v1` (1.5 deg, ours) | 1 | 1 | 0 | 7 | 13 | +6 |
| `real_like_zero_shift_3deg_v1` (3 deg, ours) | 6 | 2 | -4 | 44 | 17 | -27 |
| `real_like_zero_shift_5deg_v1` (5 deg, ours) | 11 | 2 | -9 | 77 | 19 | -58 |

- **Pre-registered decision rule outcome (`report.json` `verdict`): `zero_error_hurts` (via the pooled tie-breaker):**
  - On `lift_act_ft` alone, pickups dropped from `20` of `30` (`real_like_v1`) to `16` of `30` at `3` degrees and `11` of `30` at `5` degrees. Because `16` is neither `<= 14` (the single-policy `hurts` threshold) nor `>= 17` at both `3` and `5` degrees (the `does_not_hurt` threshold), `lift_act_ft` landed in the pre-registered `otherwise` band (`15` or `16` at `3` degrees).
  - The pre-registered tie-breaker (`decision_rule.otherwise` in `notes/zero-shift-20261129-predictions.json` and `tools/zero_shift_report.py` line `78`) therefore decided the verdict using the pooled eight policies of Experiment 51: they dropped from `153` of `240` (`real_like_v1`) to **`126` of `240`** at `3` degrees (`44` lost, `17` gained), which is `<= 129` and triggers `verdict = "zero_error_hurts"`.
- **Every single policy shows the same dose-response shape across `1.5`, `3.0`, and `5.0` degrees:**
  - At `1.5` degrees, no policy is hurt: `lift_act_ft` scores `20` of `30` vs `20` without an offset (`1` lost, `1` gained), and the pooled eight of Experiment 51 score `159` of `240` vs `153` without an offset (`7` lost, `13` gained).
  - At `3.0` degrees, all `9` policies drop below their no-offset pickup count (`lift_act_ft` `20 -> 16`; `base` `36 -> 32`; `off` `38 -> 29`; `prev` `41 -> 35`; `offprev` `38 -> 30`; pooled `153 -> 126`).
  - At `5.0` degrees, contract pickups drop sharply again (`lift_act_ft` `16 -> 11`; `base` `32 -> 22`; `off` `29 -> 25`; `prev` `35 -> 21`; `offprev` `30 -> 27`; pooled `126 -> 95`).

---

### 2. Pre-registered predictions: what held and what failed (`in/predictions.json`)

All four predictions registered before the run in `notes/zero-shift-20261129-predictions.json` (`in/predictions.json`) are evaluated below:

| ID | Pre-registered prediction | Target bar | Observed (`report.json`) | Verdict |
|---|---|---|---|---|
| `hurts_at_3` | With the true start pose shifted by up to 3 degrees, the high-lift ACT picks the cube up 14 times or fewer in 30 (20 without an offset). | `lift_act_ft <= 14 / 30` at `3 deg` | **`16 / 30`** (`6` lost, `2` gained vs `20 / 30` without offset) | **FAILED** |
| `dose_response` | Pickups of the high-lift ACT do not rise with the size of the shift: 1.5 degrees at least as many as 3, and 3 at least as many as 5. | `pick(1.5) >= pick(3) >= pick(5)` | **`20 >= 16 >= 11`** (also holds on Exp 51 pooled: `159 >= 126 >= 95`) | **HELD** |
| `small_shift_tolerated` | At 1.5 degrees the high-lift ACT is within 3 pickups of its 20 without an offset. | `17 <= pick(1.5) <= 23` | **`20 / 30`** (difference `0` vs `20 / 30` without offset) | **HELD** |
| `readings_training_does_not_help` | At 3 degrees, the two policies trained with readings-only offsets (`off`) are not 5 or more pickups of 60 above the two baselines (`base`): experiment 51's randomization does not teach this. | `off - base < +5` of `60` at `3 deg` | `off`: **`29 / 60`** (`15 + 14`) vs `base`: **`32 / 60`** (`16 + 16`), diff **`-3`** (`offprev` `30` vs `prev` `35`, diff `-5`) | **HELD** |

Plain summary of what held and what failed:
- **`hurts_at_3` failed** by `2` pickups (`16` of `30` observed vs `<= 14` predicted). As shown in Section 3 below, `lift_act_ft` actually completed the physical 30-frame strict-grasp lift (`>= 20 mm`) on `21` of `30` rollouts at `3` degrees (matching its `21` physical lifts without an offset), and `4` of its `6` lost contract pickups were disqualified at step `1` by a true-frame shoulder-floor check in `MujocoTaskAdapter.measurement()`.
- **`dose_response`, `small_shift_tolerated`, and `readings_training_does_not_help` all held.** At `1.5` degrees `lift_act_ft` tied its baseline (`20` of `30`), contract pickups fell monotonically from `1.5` to `3` to `5` degrees (`20 -> 16 -> 11`), and `off` did not beat `base` at `3` degrees (`29` vs `32` of `60`).

---

### 3. Code and telemetry diagnosis 1: Why contract pickups fell at 3 and 5 degrees while physical lifts barely moved

Reading the per-rollout `evaluation.json` and `telemetry/*.json` files alongside the code that computes `pickup_completed` (`src/so_arm101_v2/contracts/task.py`, `src/so_arm101_v2/contracts/pick_place.py`, and `src/so_arm101_v2/simulation/adapter.py`) reveals an critical discrepancy in how `command_bound_violation` is evaluated under `joint_offset_pose = True`:

1. **In `MujocoTaskAdapter.apply_policy_command()` (`src/so_arm101_v2/simulation/adapter.py` lines `517` to `531`), commit `2b64ab8` updated the command gate (`bench_hold_decision`) to run on the shifted readings (`gate_on_readings = True`):**
   Because the physical runner only has the encoder readings, the gate checks `requested_act` against `shoulder_floor = -92.0` physical units (`-2.8902652` ACT units) in the **readings** frame, and only subtracts `offset` when writing `qpos` to the MuJoCo actuators.
2. **However, `MujocoTaskAdapter.measurement()` (`src/so_arm101_v2/simulation/adapter.py` lines `619` to `620`) was not updated and still checks the shoulder floor in the true MuJoCo frame:**
   ```python
   command_bound_violation=command.command_bound_violation or bool(
       self.bench is not None and self.mujoco_qpos()[1] < self.bench.mujoco_low[1]),
   ```
   Here `self.bench.mujoco_low[1] = -1.5433073 rad` is the `-92.0` physical-unit shoulder floor mapped through `joint_map.act_to_mujoco()` in the **true** frame (the mechanical limit of the SO-101 joint in `jm.mujoco_low[1]` is `-1.681243 rad`, `7.90 deg` lower).
3. **The nominal reset pose sits only `2.094` ACT-degrees (`1.164` physical units, `0.02006` MuJoCo radians) above that `-92.0` floor:**
   At reset, `reset_physical[1] = -90.83629` physical units (`reset_act[1] = -2.8537064` ACT units, `reset_qpos[1] = -1.5232427 rad`). When `_shift_start_pose()` places the arm at `true_act = reset_act - offset`, any episode draw whose shoulder-lift offset (`offset[1]`) exceeds `+2.094` ACT-degrees starts at step `0` with true `mujoco_qpos()[1] < -1.5433073 rad` while its reading is still `-90.84` physical units (safely above `-92.0`):
   - At **`1.5` degrees**, the maximum possible draw is `+1.50 deg < +2.094 deg`, so **`0` of `30` scenario draws** start below `bench.mujoco_low[1]`.
   - At **`3.0` degrees**, **`6` of `30` scenario draws** have `offset[1] > +2.094 deg`: `pose_000_r2` (`+2.94 deg`), `pose_002_r2` (`+2.81 deg`), `pose_006_r1` (`+2.22 deg`), `pose_006_r2` (`+2.65 deg`), `pose_007_r0` (`+2.49 deg`), and `pose_008_r1` (`+2.92 deg`).
   - At **`5.0` degrees**, **`11` of `30` scenario draws** have `offset[1] > +2.094 deg`: the `6` draws above plus `pose_000_r0` (`+2.12 deg`), `pose_001_r2` (`+3.36 deg`), `pose_002_r0` (`+2.10 deg`), `pose_005_r1` (`+2.31 deg`), and `pose_008_r0` (`+2.74 deg`).
4. **On those `6` draws at `3` degrees and `11` draws at `5` degrees, the gate in `apply_policy_command()` does not hold the arm (`command.command_bound_violation` is `False`), yet `adapter.measurement()` flags `command_bound_violation = True` for steps `1` to `13` while the shoulder lifts toward the survey pose:**
   In `evaluate_task_step()` (`src/so_arm101_v2/contracts/task.py` line `325`), a single `command_bound_violation` at step `1` sets `pickup_state.invalidated = True` for the whole episode, which forces `pickup_completed = False` even when the policy grasps and lifts the cube cleanly to `100 mm`.
5. **Why the scripted teacher (`27, 27, 27, 26, 23`) did not hit this step-1 invalidation:**
   In `PrivilegedStagedController._plan()` (`src/so_arm101_v2/simulation/privileged.py` lines `292` and `515`), `policy.reset(adapter)` computes `start = np.clip(adapter.mujoco_qpos(), low_b, high_b)` and calls `self._set_arm(adapter, observation_start)`, which overwrites `adapter.data.qpos[1]` back up to `bench.mujoco_low[1] = -1.5433073 rad` before step `1` executes. Learned policies (`ResidualChunkPolicy.reset`) do not mutate `adapter.data.qpos`.

Re-scoring every rollout from `telemetry/*.json` separates (a) official contract **pickups** (`pickup_completed`), (b) **readings-frame pickups** (`pickup_completed` when `measurement()` checks the shoulder floor in the readings frame, matching `apply_policy_command`), and (c) **physical 30-frame lifts** (`strict_bilateral_grasp` and `cube_height_gain_m >= 0.020 m` for `>= 30` consecutive frames, regardless of safety flags):

| Policy / group | Metric | `real_like_v1` (no offset) | `real_like_offset_v1` (readings 3 deg) | `zero_shift_1p5deg_v1` (1.5 deg) | `zero_shift_3deg_v1` (3 deg) | `zero_shift_5deg_v1` (5 deg) |
|---|---|---|---|---|---|---|
| **`lift_act_ft` (of 30)** | Contract `pickups` (`report.json`) | 20 | 19 | 20 | 16 | 11 |
| **`lift_act_ft` (of 30)** | Readings-frame `pickups` (no step-1 true-floor flag) | **20** | **19** | **20** | **20** (+4) | **16** (+5) |
| **`lift_act_ft` (of 30)** | Physical 30-frame strict-grasp lifts (`>= 20 mm`) | **21** | **19** | **20** | **21** | **19** |
| `base` summed (of 60) | Contract / Readings-frame / Physical lifts | 36 / 36 / 41 | 37 / 38 / 42 | 40 / 40 / 46 | 32 / 40 / 48 | 22 / 33 / 37 |
| `off` summed (of 60) | Contract / Readings-frame / Physical lifts | 38 / 38 / 42 | 35 / 35 / 39 | 33 / 33 / 37 | 29 / 35 / 37 | 25 / 37 / 42 |
| `prev` summed (of 60) | Contract / Readings-frame / Physical lifts | 41 / 41 / 41 | 42 / 43 / 44 | 44 / 44 / 44 | 35 / 45 / 46 | 21 / 36 / 41 |
| `offprev` summed (of 60) | Contract / Readings-frame / Physical lifts | 38 / 38 / 43 | 41 / 41 / 45 | 42 / 42 / 46 | 30 / 39 / 44 | 27 / 43 / 47 |
| **Exp 51 pooled (of 240)** | Contract `pickups` (`report.json`) | 153 | 155 | 159 | 126 | 95 |
| **Exp 51 pooled (of 240)** | Readings-frame `pickups` (no step-1 true-floor flag) | **153** | **157** (+2) | **159** | **159** (+33) | **149** (+54) |
| **Exp 51 pooled (of 240)** | Physical 30-frame strict-grasp lifts (`>= 20 mm`) | **167** | **170** | **173** | **175** | **167** |

- **At `3` degrees, the entire pickup drop in `report.json` comes from the step-1 true-frame shoulder-floor flag:**
  - For `lift_act_ft`, `4` of the `6` paired pickup losses at `3` degrees (`pose_006_r1` with `103.5 mm` lift and `7` step-1..7 clip frames, `pose_006_r2` with `102.5 mm` lift and `8` step-1..8 clip frames, `pose_007_r0` with `99.9 mm` lift and `6` step-1..6 clip frames, and `pose_008_r1` with `101.3 mm` lift and `10` step-1..10 clip frames) physically grasped and lifted the cube `~100 mm` with zero gate holds, zero limiter frames, and zero unsafe contacts before the lift; restoring them brings `lift_act_ft` back to **`20` of `30`** (`21` physical lifts).
  - For Experiment 51's eight policies pooled, `29` of the `44` paired pickup losses at `3` degrees (`33` rollouts in all) physically completed the 30-frame strict-grasp lift with zero gate holds or limiter frames before the lift and were disqualified solely by `mujoco_qpos()[1] < bench.mujoco_low[1]` during actions `1` to `13`; restoring them brings the pooled count from `126` to **`159` of `240`** (above `153` without an offset and above the `129` threshold).
- **At `5` degrees, even after removing the step-1 true-frame floor flag, `lift_act_ft` still drops from `20` to `16` of `30` (and `base` from `36` to `33` of `60`, `prev` from `41` to `36` of `60`):**
  - On `lift_act_ft` at `5` degrees, `5` rollouts (`pose_001_r2`, `pose_005_r1`, `pose_006_r1`, `pose_006_r2`, `pose_008_r0`) lift `97.1` to `105.6 mm` and lose `pickup_completed` only to the step-1 true-floor flag, `3` rollouts (`pose_002_r1`, `pose_003_r2`, `pose_007_r1`) lift `90.4` to `105.2 mm` but trigger pre-lift relative-limit holds (`delta_limiter_activated`), and `11` rollouts fail to lift at all (including `pose_007_r0` at `2.3 mm` and `pose_008_r1` at `3.7 mm` with `30` unsafe-contact frames).

---

### 4. Code and telemetry diagnosis 2: Why eye-in-hand replanning cancels sideways zero shifts by step 250, while vertical closure error (`dz`) grows with the shift

Why did `real_like_zero_shift_3deg_v1` physically grasp and lift the cube as often as `real_like_v1` (`21` of `30` on `lift_act_ft`, `175` vs `167` of `240` on Experiment 51 pooled) instead of missing sideways by `~14 mm` as open-loop geometry (`200 mm x sin(4 deg)`) would predict?

Inspecting `ResidualChunkPolicy.predict()` (`src/so_arm101_v2/simulation/residual_policy.py`) and the 30-rollout joint trajectories across actions `1, 30, 60, 90, 180, 250` shows two mechanisms:

1. **Why `real_like_zero_shift_3deg_v1` and Experiment 51's `real_like_offset_v1` converge to within `~1 mm` by jaw closure (step `250`):**
   - At step `1`, `real_like_offset_v1` starts at the true reset pose (`0.00 mm` 3D jaw shift from `real_like_v1`), whereas `real_like_zero_shift_3deg_v1` starts shifted by `-offset` (`4.06 mm` median 3D jaw shift, `[1.29, 1.87, 1.19, 1.65, 1.42] deg` median absolute per-joint shift across the `30` draws).
   - However, during the opening survey move (actions `0` to `60`, held to `90`), the policy replans at **step `30`** and uses the joint readings (`current_act`) to drive the three joints that move to the survey pose (`shoulder_lift`, `elbow_flex`, `wrist_flex`) to the fixed survey readings (`viewing_qpos`). Thus, by **step `60` and step `90` (the survey pose)**, even in `real_like_offset_v1` those three joints have already shifted to `viewing_qpos - offset` (`3.96 mm` median 3D jaw shift from `real_like_v1` on `lift_act_ft`, vs `4.11 mm` for `real_like_zero_shift_3deg_v1`). At step `90`, the two regimes differ only on `shoulder_pan` (`1.29 deg` median difference, because pan stays near zero during the survey move) and `wrist_roll` (`0.39 deg`), a `1.63 mm` median 3D jaw difference.
   - From **step `90` to `180` to `250`**, the wrist camera is mounted on the hand (`gripper` body). When the hand starts shifted in `shoulder_pan` at step `90`, the cube shifts in the opposite direction inside the wrist-camera image, and the eye-in-hand residual policy (`execute 30`, replanning at `90, 120, 150, 180, 210, 240`) steers the jaws onto the cube, shrinking the median `shoulder_pan` difference between `real_like_zero_shift_3deg_v1` and `real_like_offset_v1` from `1.29 deg` (step `90`) to `0.33 deg` (step `180`) and `0.27 deg` (step `250`), with a **`0.94 mm`** median 3D jaw difference at step `250` on `lift_act_ft` (`1.08 mm` on `base_s202`).

2. **What genuinely degrades under joint-zero errors: vertical jaw height (`dz_median_mm`) and `not_descended` (`dz > 6.0 mm`) at step `250`:**
   Because the wrist camera looks down along the gripper axis, sideways (`lat`) position is directly resolved in image pixels, whereas **height above the table (`z`)** lies along the camera's optical axis. Policies trained without joint offsets (`lift_act_ft`, `base`, `prev`) rely on the joint readings (`state`) for jaw height, so when the joint zeros are wrong, their vertical closure error `dz_median_mm` grows monotonically with the zero shift:

| Policy | Metric at step `250` (`report.json` / `result.json`) | `real_like_v1` (no offset) | `real_like_offset_v1` (readings 3 deg) | `zero_shift_1p5deg_v1` (1.5 deg) | `zero_shift_3deg_v1` (3 deg) | `zero_shift_5deg_v1` (5 deg) |
|---|---|---|---|---|---|---|
| `lift_act_ft` | Lateral med / Vertical `dz` med (mm) | 7.79 / **1.05** | 9.43 / **5.42** | 9.37 / **2.52** | 7.90 / **5.13** | 9.21 / **6.37** |
| `lift_act_ft` | Within tolerance (`<=8 lat, <=6 dz`) / Not descended (`dz > 6 mm`) | 16 / **9** | 12 / **12** | 14 / **9** | 15 / **10** | 9 / **14** |
| `base_s202` | Lateral med / Vertical `dz` med (mm) | 6.54 / **1.13** | 7.60 / **4.58** | 6.65 / **2.28** | 6.75 / **4.25** | 7.94 / **6.43** |
| `base_s202` | Within tolerance / Not descended (`dz > 6 mm`) | 16 / **9** | 16 / **9** | 18 / **6** | 16 / **8** | 12 / **12** |
| `base_s101` | Lateral med / Vertical `dz` med (mm) | 10.51 / **1.73** | 6.61 / **4.77** | 5.83 / **2.35** | 6.50 / **4.71** | 8.92 / **6.20** |
| `base_s101` | Within tolerance / Not descended (`dz > 6 mm`) | 14 / **7** | 15 / **5** | 19 / **2** | 16 / **6** | 9 / **11** |
| `off_s202` | Lateral med / Vertical `dz` med (mm) | 4.32 / **3.08** | 5.42 / **3.46** | 5.59 / **3.60** | 5.67 / **3.58** | 6.04 / **4.36** |
| `off_s202` | Within tolerance / Not descended (`dz > 6 mm`) | 17 / **8** | 17 / **8** | 16 / **9** | 17 / **8** | 17 / **6** |
| `off_s101` | Lateral med / Vertical `dz` med (mm) | 4.49 / **2.66** | 4.17 / **3.21** | 4.93 / **2.27** | 5.12 / **2.74** | 4.02 / **4.91** |
| `off_s101` | Within tolerance / Not descended (`dz > 6 mm`) | 18 / **4** | 16 / **9** | 16 / **7** | 15 / **9** | 15 / **6** |
| `prev_s202` | Lateral med / Vertical `dz` med (mm) | 5.26 / 4.91 | 6.79 / 5.61 | 5.14 / 5.24 | 6.10 / 5.48 | 6.31 / 5.69 |
| `prev_s101` | Lateral med / Vertical `dz` med (mm) | 5.28 / 5.22 | 4.71 / 5.42 | 5.21 / 5.30 | 6.06 / 5.32 | 6.87 / 5.38 |
| `offprev_s202` | Lateral med / Vertical `dz` med (mm) | 5.42 / 5.46 | 4.90 / 5.50 | 5.15 / 5.62 | 5.24 / 5.61 | 6.77 / 5.55 |
| `offprev_s101` | Lateral med / Vertical `dz` med (mm) | 4.18 / 5.60 | 4.39 / 5.59 | 4.44 / 5.62 | 5.60 / 5.61 | 6.83 / 5.64 |

- **On `lift_act_ft` and both `base` seeds (trained without joint offsets), `dz_median_mm` rises nearly fourfold at `3` degrees (`1.05 -> 5.13 mm`, `1.13 -> 4.25 mm`, `1.73 -> 4.71 mm`) and crosses the `6.0 mm` vertical tolerance at `5` degrees (`6.37 mm`, `6.43 mm`, `6.20 mm`),** where `not_descended` climbs to `14/30`, `12/30`, and `11/30` (and signed `dz` median on `lift_act_ft` is `+3.12 mm` at `3` degrees and `+3.40 mm` at `5` degrees, stopping high just like the live misses).
- **On `off_s202` and `off_s101` (trained with joint offsets in Experiment 51), `dz_median_mm` stays below `5.0 mm` even at `5` degrees (`4.36 mm` and `4.91 mm`),** `not_descended` at `5` degrees is half that of `base` (`6 + 6 = 12` of `60` vs `12 + 11 = 23` of `60`), `within_tolerance` closures at `5` degrees are `17 + 15 = 32` of `60` vs `base`'s `12 + 9 = 21` of `60`, and at `5` degrees `off` and `offprev` beat `base` and `prev` on both contract pickups (`25` and `27` vs `22` and `21` of `60`) and readings-frame pickups (`37` and `43` vs `33` and `36` of `60`).

---

### 5. What this means for the decision

1. **By the pre-registered rule, `verdict = "zero_error_hurts"` (`126 <= 129` of `240` on Experiment 51's pooled eight at `3` degrees), but the mechanism is split in two:**
   - **Up to `3` degrees**, eye-in-hand replanning (`execute 30`) already keeps physical 30-frame strict-grasp lifts flat (`21/30` on `lift_act_ft`, `175/240` vs `167/240` on Experiment 51 pooled), because the wrist camera moves with the hand and the step-30 replan already shifted `shoulder_lift`, `elbow_flex`, and `wrist_flex` to `viewing_qpos - offset` in Experiment 51. The `3`-degree drop in contract `pickup_completed` (`20 -> 16` on `lift_act_ft`, `153 -> 126` pooled) comes from `MujocoTaskAdapter.measurement()` (`src/so_arm101_v2/simulation/adapter.py` line `620`) checking the `-92.0` shoulder floor (`bench.mujoco_low[1]`) in the **true** frame at step `1` on the `6` of `30` draws where `offset[1] > +2.094 deg`.
   - **In vertical closure height (`dz`) and at `5` degrees**, joint-zero errors genuinely hurt policies trained without offsets: `dz_median_mm` on `lift_act_ft` grows from `1.05 mm` (`0 deg`) to `2.52 mm` (`1.5 deg`), `5.13 mm` (`3 deg`), and `6.37 mm` (`5 deg`), and readings-frame pickups on `lift_act_ft` drop from `20/30` to `16/30` at `5` degrees (`36/60` to `33/60` on `base`).
2. **Why the physical high-lift ACT missed `6` of `15` live grasps (~`12 mm` high and short in Experiment 48):**
   A `3`-degree random zero shift in simulation produces a `+3.12 mm` signed median vertical bias (`5.13 mm` `|dz|` median) and does not by itself cause `6` of `15` missed grasps at `execute 30` unless either (a) the physical arm's actual zero errors on `shoulder_lift`, `elbow_flex`, or `wrist_flex` exceed `3` degrees in the direction that raises the jaws (`5` degrees reaches `6.37 mm` `|dz|` median and `14/30` `not_descended`), or (b) the wrist camera mount / lens pitch has a separate tilt that eye-in-hand replanning cannot cancel.
3. **Order of operations for Experiments 70 and 75:**
   - Run **Experiment 70 (the physical bubble-level check)** first to measure the real arm's zero errors on `shoulder_lift`, `elbow_flex`, and `wrist_flex` before spending GPU hours on Experiment 75.
   - Fix `MujocoTaskAdapter.measurement()` (`src/so_arm101_v2/simulation/adapter.py` line `620`) so that under `joint_offset_pose = True` the `-92.0` shoulder-floor check uses the readings frame (as `apply_policy_command` already does), reserving true-frame bound violations for the actual mechanical limit (`jm.mujoco_low[1] = -1.681243 rad`).

---

### 6. Limits

- **Simulation only, `30` rollouts per cell (`10` held-out placements x `3` random offset draws):** A single cell of `30` has a binomial standard error of about `2.5` pickups, and `3` draws per placement do not cover all combinations of signs across the `5` joints (`2^5 = 32` sign corners).
- **Random per-episode direction versus a fixed physical error:** Each rollout draws an independent uniform vector in `[-d, +d]^5`. On the physical arm the zero error is one fixed vector; if that fixed vector has aligned signs on `shoulder_lift`, `elbow_flex`, and `wrist_flex` (all raising the jaw), its vertical error equals the worst corner of the cube rather than the median draw.
- **Step-1 true-frame shoulder-floor check in `adapter.measurement()`:** Because `reset_physical[1] = -90.84` is only `2.094` ACT-degrees above `shoulder_floor = -92.0`, `6` of `30` draws at `3` degrees and `11` of `30` draws at `5` degrees start with `mujoco_qpos()[1] < bench.mujoco_low[1]` in the true frame and are invalidated at step `1` even when the readings are legal and the arm completes a `100 mm` lift.
- **Camera mount orientation is coupled to the gripper body:** Shifting the arm joints shifts the wrist camera with the hand, so eye-in-hand visual feedback cancels lateral shifts; a separate camera-mount pitch error relative to the jaw tips is not tested here.

---

### 7. What to run next

1. **Run Experiment 70 (bubble-level check of the physical arm's link angles against the joint map):** Measure the real zero error on the upper arm (`shoulder_lift`), forearm (`elbow_flex`), and gripper (`wrist_flex`) across three poses each, and correct `measured_20260908b_so101` if any link is off by more than `1.5` degrees.
2. **Patch `MujocoTaskAdapter.measurement()` (`src/so_arm101_v2/simulation/adapter.py` line `620`) and re-run `tools/zero_shift_report.py`:** Under `joint_offset_pose = True`, check the `-92.0` shoulder floor on the readings frame (`observed_act`) rather than `self.mujoco_qpos()[1] < self.bench.mujoco_low[1]`, so step-1 start poses within `[-90.84, -92.0]` in readings are not falsely invalidated before the survey move lifts the shoulder.
3. **If Experiment 70 finds residual zero uncertainty above `3` degrees (or after Experiment 61 finishes the 3-seed ACT baseline redo), run Experiment 75:** Train with start-pose shift randomization (`joint_offset_pose = True`) at the measured bound so the policy learns vertical closure height (`dz`) from the wrist image rather than from `state`, as `off` partially did at `5` degrees (`dz` median `4.36` and `4.91 mm` vs `base`'s `6.43` and `6.20 mm`).
