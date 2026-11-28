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

<!-- written by OpenClaw from the queue's files, 20261128T140952; not reviewed -->
## Results (2026-11-28)

Experiment 59 (task-spooler jobs `25` to `48`, results in `artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/training_order_20261127/report.json`) tested whether an **Action Chunking Transformer (ACT)** policy (`51,593,094` trainable parameters) learns more efficiently when it is trained on the low-level approach skill (**Skill A**, actions `0` to `249` across soft-to-stiff servos from `capture7200`, cut off before jaw closure at `CLOSURE_STEP = 250`) in the first half of training (`10,000` steps) and on the combined approach-plus-full-task dataset (`A + B`, adding `2,400` whole `480`-action demonstrations on stiff servos from `cap2400`) in the second half (`10,000` steps), compared to starting on the narrow full task (`B` then `A + B`, `high_first`) or mixing both from the start (`A + B` then `A + B`, `mixed`) under the exact same `20,000`-step budget (`2.56 M` sample views at batch size `128`) and learning-rate restart at step `10,000`. An extra fourth arm (`low_then_high`, `A` then `B` only) tested whether the soft-servo approach is forgotten without replay in the second half, and Experiment 58's `test` policy (`A + B` trained for `40,000` steps in one schedule) served as the full-budget `reference`.

In our pipeline, a **policy** maps one wrist-camera image (`256 x 256` RGB) and a 7-number **state** vector (`6` normalized joint angles plus episode `progress = action_index / 479`) to a **chunk** of `90` future residual joint commands (target joint angle minus current joint angle, in normalized units where `1.0 = pi rad = 180 deg`). **Replanning every 30 actions** (`execute 30`) means executing the first `30` actions of each `90`-action chunk before taking a new camera image. Every policy was evaluated on the `100` unseen probe placements (`suite seed 31`) on both the **stiff scene** (`so101`, nominal position servos with proportional gain `kp = 50.0`) and the **soft scene** (`so101_servo`, measured real-arm servos where the elbow has `kp = 6.481` and sags under load).

The decision that hinges on this experiment is whether our multi-stage curriculum needs a staged training schedule (spending steps on cheap approach-only data first before introducing whole demonstrations), or whether mixing all data from step `0` is sufficient and safer.

---

### 1. Headline comparison and the registered decision rule (`report.json`)

In `tools/training_order_report.py`, an **A success** means the 3D jaw-to-cube offset vector `(jaw - cube)` at action `250` lies within `10 mm` (`a_tolerance_m = 0.01`) of the scripted **teacher** controller's offset on the same placement and scene. A **pickup** (`pickup_completed`) requires holding the cube in a **strict bilateral grasp** (both jaw pads pressing opposing interior cube faces) at least `20.0 mm` above the table for `30` consecutive frames (`1.0 s`) with zero **safety invalidations** (`unsafe_contact`, `command_bound_violation`, or `delta_limiter_activated`). A **success** requires completing the pickup, placing the cube at rest inside the target square (`2.0 mm` inside its edges), opening the gripper to at least `0.75 rad` (`minimum_gripper_act_open`) for `10` frames, and retreating the jaws at least `40.0 mm` from the cube.

| Arm and policy | Role | First 10k / Second 10k | Stiff (`so101`): A / pickups / successes | Stiff approach err med (mm) | Stiff `unsafe` / `limit` frames | Soft (`so101_servo`): A / pickups / successes | Soft approach err med (mm) | Soft `unsafe` / `limit` frames |
|---|---|---|---|---|---|---|---|---|
| `floor` (`base_act`, s202, Exp 58) | baseline | 7,200 stiff whole, 40k steps | 90 / 87 / 87 | 3.94 | 228 / 0 | 1 / 0 / 0 | 50.91 | 364 / 912 |
| `control` mean (2 seeds, Exp 58) | baseline | stiff `A + B`, 40k steps | 93.0 / 86.0 / 86.0 | 5.27 | 233.5 / 0.0 | 1.0 / 0.0 / 0.0 | 59.69 | 179.0 / 793.0 |
| `reference`: `test_s202` (Exp 58) | baseline | `A + B`, 40k steps in 1 run | 79 / 75 / 69 | 5.18 | 601 / 0 | 80 / 42 / 38 | 3.49 | 530 / 1304 |
| `reference`: `test_s101` (Exp 58) | baseline | `A + B`, 40k steps in 1 run | 76 / 72 / 63 | 6.11 | 1018 / 11 | 79 / 41 / 39 | 3.76 | 704 / 744 |
| **`reference` mean (2 seeds, 40k)** | **baseline** | **`A + B`, 40k steps in 1 run** | **77.5 / 73.5 / 66.0** | **5.65** | **809.5 / 5.5** | **79.5 / 41.5 / 38.5** | **3.63** | **617.0 / 1024.0** |
| **`low_first_s202` (ours)** | **ours** | **`A` / `A + B`** | **64 / 24 / 1** | **7.28** | **765 / 296** | **53 / 2 / 0** | **6.46** | **524 / 1586** |
| **`low_first_s101` (ours)** | **ours** | **`A` / `A + B`** | **63 / 0 / 0** | **7.73** | **603 / 127** | **58 / 0 / 0** | **6.47** | **545 / 2073** |
| **`low_first` mean (2 seeds, 20k)** | **ours** | **`A` / `A + B`** | **63.5 / 12.0 / 0.5** | **7.51** | **684.0 / 211.5** | **55.5 / 1.0 / 0.0** | **6.47** | **534.5 / 1829.5** |
| **`high_first_s202` (ours)** | **ours** | **`B` / `A + B`** | **69 / 62 / 61** | **6.48** | **1484 / 120** | **52 / 35 / 33** | **8.49** | **1372 / 1846** |
| **`high_first_s101` (ours)** | **ours** | **`B` / `A + B`** | **79 / 73 / 67** | **4.92** | **826 / 169** | **69 / 33 / 32** | **5.01** | **805 / 1386** |
| **`high_first` mean (2 seeds, 20k)** | **ours** | **`B` / `A + B`** | **74.0 / 67.5 / 64.0** | **5.70** | **1155.0 / 144.5** | **60.5 / 34.0 / 32.5** | **6.75** | **1088.5 / 1616.0** |
| **`mixed_s202` (ours)** | **ours** | **`A + B` / `A + B`** | **74 / 68 / 67** | **6.53** | **885 / 267** | **55 / 35 / 32** | **5.85** | **1303 / 1762** |
| **`mixed_s101` (ours)** | **ours** | **`A + B` / `A + B`** | **77 / 71 / 69** | **4.73** | **1101 / 0** | **75 / 43 / 42** | **5.27** | **731 / 1020** |
| **`mixed` mean (2 seeds, 20k)** | **ours** | **`A + B` / `A + B`** | **75.5 / 69.5 / 68.0** | **5.63** | **993.0 / 133.5** | **65.0 / 39.0 / 37.0** | **5.56** | **1017.0 / 1391.0** |
| **`low_then_high_s202` (ours)** | **ours** | **`A` / `B` (no replay)** | **19 / 12 / 4** | **15.96** | **985 / 0** | **1 / 0 / 0** | **52.27** | **190 / 2282** |
| **`low_then_high_s101` (ours)** | **ours** | **`A` / `B` (no replay)** | **44 / 27 / 5** | **11.92** | **829 / 0** | **5 / 0 / 0** | **48.39** | **42 / 1237** |
| **`low_then_high` mean (2 seeds)** | **ours** | **`A` / `B` (no replay)** | **31.5 / 19.5 / 4.5** | **13.94** | **907.0 / 0.0** | **3.0 / 0.0 / 0.0** | **50.33** | **116.0 / 1759.5** |
| `ceiling` (`physv2_act`, s202, Exp 58) | baseline | 7,143 all-strength whole, 40k | 72 / 67 / 60 | 7.35 | 930 / 278 | 90 / 82 / 76 | 2.40 | 130 / 1658 |

- **Registered decision rule (`report.json`): `ORDER HURTS` (read on `so101_servo`):** Because `high_first` (`32.5`) and `mixed` (`37.0`) both scored at least `20` on the soft scene (`floor = 20`), the decision is read on soft-scene successes (`decision_read_on = "so101_servo"`). `low_first` averaged **`0.0`** soft-scene successes (`0` and `0`), which is `37.0` below `mixed` (`37.0`, exceeding the `10`-point margin for `ORDER HURTS`).
- **`mixed` at `20,000` steps already matches the `40,000`-step `reference`, and `high_first` is within the `10`-point noise margin of `mixed`:** On the soft scene, `mixed` at `20,000` steps (`37.0` successes, `39.0` pickups) is within **`1.5` successes** of the `40,000`-step `reference` (`38.5` successes, `41.5` pickups), and on the stiff scene `mixed` (`68.0` successes, `69.5` pickups) is `2.0` above `reference` (`66.0` successes, `73.5` pickups). Meanwhile, `high_first` (`32.5` soft successes, `64.0` stiff successes) trails `mixed` by only `4.5` on soft and `4.0` on stiff (both well inside the registered `10`-point margin), showing that `10,000` second-half steps of `A + B` were enough to acquire the soft-servo approach on top of a stiff-only first half.
- **Why `low_first` collapsed after step `250` (`63.5` stiff `A` -> `0.5` successes; `55.5` soft `A` -> `0.0` successes):** `low_first` did **not** fail to learn the approach (`55.5` soft `A` successes at `6.47 mm` median error, within `5.0` of `high_first`'s `60.5` and `9.5` of `mixed`'s `65.0`). Instead, as proven in Section 3 below, starting the second half with `--init-checkpoint` from a cut-off first half (`first_a`, trained with `--cut-actions 250`) copied `first_a`'s cut-off state quantile statistics (`stats.json`) into the second half. Because `first_a` only saw actions `0` to `240`, its 99th-percentile episode progress was `state_q99[6] = 0.50104` (`240 / 479`) instead of `0.97704`, and `QuantileStats.norm_state` (`src/so_arm101_v2/learning/pi05.py`) **clipped the `progress` input to `+1.0` on every action from step `240` to `479`**, blinding `low_first` and `low_then_high` to time throughout the grasp, lift, carry, release, and retreat.

---

### 2. Registered predictions: what held and what failed

All four predictions registered before the run in `notes/training-order-20261127.md` (`in/note.md`) are scored below:

| # | Registered prediction | Target bar | Observed (`execute 30`, 2-seed mean) | Verdict |
|---|---|---|---|---|
| 1 | `low_first` beats `high_first` by at least `10` on the soft scene (order matters when the high skill sits on the low one) | `low_first - high_first >= +10` on `so101_servo` | `low_first`: **`0.0`** (`0`, `0`) vs `high_first`: **`32.5`** (`33`, `32`), diff **`-32.5`** (on `A`: `55.5` vs `60.5`, diff **`-5.0`**) | **FAILED** |
| 2 | `low_first` beats `mixed` by at least `10` on the soft scene (held weakly before the run) | `low_first - mixed >= +10` on `so101_servo` | `low_first`: **`0.0`** (`0`, `0`) vs `mixed`: **`37.0`** (`32`, `42`), diff **`-37.0`** (on `A`: `55.5` vs `65.0`, diff **`-9.5`**) | **FAILED** |
| 3 | All three decision arms keep at least `60` successes on the stiff scene | `low_first`, `high_first`, `mixed >= 60` on `so101` | `mixed`: **`68.0`** (`67`, `69`), `high_first`: **`64.0`** (`61`, `67`), `low_first`: **`0.5`** (`1`, `0`; `A = 63.5`) | **FAILED** (`high_first` and `mixed` held `>= 60`; `low_first` failed at `0.5`) |
| 4 | `low_then_high` loses the soft scene: at least `15` below `low_first` there (the soft-servo approach is forgotten without replay), while staying within `10` of `low_first` on the stiff scene | Soft: `low_then_high <= low_first - 15`; Stiff: `\|low_then_high - low_first\| <= 10` | On raw `successes`: soft **`0.0` vs `0.0`** (diff `0.0`), stiff **`4.5` vs `0.5`** (diff `+4.0`, within `10`). On approach `A` successes (unclipped): soft **`3.0` vs `55.5`** (diff **`-52.5`**, forgotten!), stiff **`31.5` vs `63.5`** (diff `-32.0`) | **HALF** (forgetting of soft approach `A` held by `-52.5` placements and stiff `successes` gap was `4.0 <= 10`, but raw soft `successes` gap was `0.0` because `low_first` was also `0.0` after step 250) |

Plain summary of which predictions failed and why:
- **Predictions 1 and 2 failed** on both task successes (`0.0` vs `32.5` and `37.0`) and approach `A` successes (`55.5` vs `60.5` and `65.0`). Even before step `250` (where state normalization was unclipped), training on `A` first gave no advantage over `mixed` or `high_first` after `10,000` second-half steps on `A + B`.
- **Prediction 3 failed** for `low_first` (`0.5` stiff successes, despite `63.5` stiff `A` successes), while holding for `high_first` (`64.0`) and `mixed` (`68.0`), because the inherited `first_a` quantile statistics clipped `progress` at `+1.0` after action `240` in `low_first`.
- **Prediction 4 held in substance (forgetting without replay) and half-held on the literal numbers:** Without replay of `A` in the second half, `low_then_high` completely lost the soft-servo approach (`A` successes dropped from `55.5` in `low_first` to **`3.0`** in `low_then_high`, and median soft-scene approach error jumped from `6.47 mm` to **`50.33 mm`**), but because `low_first`'s post-250 execution was also zeroed out by the `stats.json` clip, both arms scored `0.0` soft-scene task successes.

---

### 3. Root-cause diagnosis of `low_first`: `--init-checkpoint` inherited `first_a`'s cut-off `stats.json`, clipping `progress` to `+1.0` after action `240`

Why did `low_first` reach the cube within `10 mm` at step `250` on `64` and `63` of `100` stiff placements (`53` and `58` on soft) and achieve the **lowest** held-out start-90 MSE of any seed-202 run (`1.70e-4` mean, `1.11e-4` median), yet score `1` and `0` stiff successes (`0` and `0` soft)?

Reading `tools/vla_finetune.py` (lines `206` to `213`), `src/so_arm101_v2/learning/pi05.py` (`CaptureSource.load` and `QuantileStats.norm_state`), and the `stats.json` files of all `14` training runs reveals a pipeline bug whenever `--init-checkpoint` is initialized from a `--cut-actions` checkpoint:

1. **In the first half (`first_a_s202` and `first_a_s101`), `--cut-actions 250` restricted candidate rows to `action_index < 250` (`0, 30, 60, 90, 120, 150, 180, 210, 240`):**
   When `QuantileStats.from_sources` computed the 1st and 99th percentiles (`state_q01`, `state_q99`, `action_q01`, `action_q99`) for `first_a`, the episode progress channel (`state` dimension `6`, `progress = action_index / 479`) never exceeded `240 / 479 = 0.5010438561439514`, and the 90-step gripper action residual (`action` dimension `5`) never saw the full jaw-closing jump at step `250`.
2. **In the second half (`low_first` and `low_then_high`), `tools/vla_finetune.py` line `209` loaded `init["stats"]` from `first_a/model/act.pt` instead of recomputing `stats.json` on the full-episode data:**
   ```python
   elif init is not None:
       stats = QuantileStats.from_json(init["stats"])      # the weights were trained under these statistics
       atomic_json(stats_path, stats.to_json())
   ```
3. **In `QuantileStats.norm_state` (`src/so_arm101_v2/learning/pi05.py` line `271`), state inputs are hard-clipped to `[-1.0, +1.0]`:**
   ```python
   def norm_state(self, state: np.ndarray) -> np.ndarray:
       span = np.maximum(self.state_q99 - self.state_q01, 1e-8)
       return np.clip(2.0 * (state - self.state_q01) / span - 1.0, -1.0, 1.0)
   ```

Comparing `stats.json` and the normalized `progress` input (`norm_state[6]`) across arms shows the exact distortion:

| Run group (`stats.json`) | `state_q99[6]` (`progress` 99th pct) | `action_q01[5]` (`gripper` residual 1st pct) | `norm_state[6]` at step `90` (`prog = 0.188`) | `norm_state[6]` at step `180` (`prog = 0.376`) | `norm_state[6]` at step `240` (`prog = 0.501`) | `norm_state[6]` at step `270` (`prog = 0.564`, grasp/lift) | `norm_state[6]` at step `360` (`prog = 0.752`, set-down) | `norm_state[6]` at step `420` (`prog = 0.877`, release) |
|---|---|---|---|---|---|---|---|---|
| `reference` (`test_s202 / s101`) | `0.9770` | `-0.9915 / -0.9994` | `-0.615` | `-0.231` | `+0.026` | `+0.154` | `+0.538` | `+0.795` |
| `first_b` & `high_first` (`s202 / s101`) | `0.9770` | `-1.0098 / -1.0098` | `-0.615` | `-0.231` | `+0.026` | `+0.154` | `+0.538` | `+0.795` |
| `first_ab` & `mixed` (`s202 / s101`) | `0.9770` | `-0.9915 / -0.9994` | `-0.615` | `-0.231` | `+0.026` | `+0.154` | `+0.538` | `+0.795` |
| **`first_a`, `low_first` & `low_then_high` (`s202 / s101`)** | **`0.5010`** | **`-0.6113 / -0.6115`** | **`-0.250`** | **`+0.500`** | **`+1.000` (clipped)** | **`+1.000` (clipped)** | **`+1.000` (clipped)** | **`+1.000` (clipped)** |

Because the bench task picks the cube up from the target square and sets it back down on the **same target square**, the arm visits nearly identical joint configurations and camera images at the start and end of the manipulation:
- **At step `270` (just grasped the cube on the square, about to hold tight and lift) versus step `396` (just set the cube back down on the square in `cap2400`, about to open the jaws and retreat):** Across the `10` held-out poses, the 6-joint state RMS difference between step `270` and step `396` is only **`2.74 deg`** (both have closed gripper state `-0.775`), while their target 90-step chunks differ by **`0.1434` MSE** (lifting with closed jaws vs opening jaws and retreating, an irreducible hedge MSE of `0.0359`).
- **At step `240` (jaws open around the cube on the square, about to close) versus step `420` (jaws open around the cube on the square after release, about to stay open and retreat):** The 5 arm joints agree within `0.01 rad`, while the target chunks demand opposite actions (close jaws and lift vs keep jaws open and pull back).

When `norm_state[6]` is clipped to `+1.000` for every step `>= 240`, the network cannot tell step `240` from step `420`, or step `270` from step `396`. Reading the closed-loop trajectories in `cells/*/trace_control.npz` shows how each seed of `low_first` and `low_then_high` broke at step `240`:

| Policy (`so101` stiff scene, 100 placements) | `A` (`<= 10 mm`) | `A` with `>= 30f` strict grasp & `>= 10 mm` lift | Clean 30f holds `>= 15 / >= 20 mm` | Requested gripper med at steps `180 / 240 / 270 / 330 / 420` (rad) | Requested shoulder lift med at steps `240 / 270 / 330 / 420` (rad) | Pickups / Successes | Pickups failing only release (`max grip < 0.75 rad`, inside square) |
|---|---|---|---|---|---|---|---|
| `teacher` (scripted baseline) | 100 | 100 (100%) | 100 / 100 | `0.863 / 0.565 / 0.065 / 0.004 / 0.863` | `+0.179 / +0.179 / -0.061 / +0.177` | 100 / 100 | 0 |
| `reference`: `test_s202` (40k) | 79 | 79 (100%) | 75 / 75 | `0.865 / 0.564 / 0.066 / 0.000 / 0.630` | `+0.179 / +0.179 / -0.061 / +0.129`* | 75 / 69 | 6 of 6 failed pickups |
| `reference`: `test_s101` (40k) | 76 | 76 (100%) | 71 / 71 | `0.865 / 0.561 / 0.076 / 0.000 / 0.441` | `+0.179 / +0.179 / -0.061 / +0.129`* | 72 / 63 | 8 of 9 failed pickups |
| **`low_first_s202` (ours)** | **64** | **34 (53%)** | **24 / 24** | **`0.868 / 0.545 / 0.186 / 0.061 / 0.058`** | **`+0.184 / +0.111 / -0.092 / -0.156`** | **24 / 1** | **23 of 23 failed pickups (`grip med 0.191 rad`)** |
| **`low_first_s101` (ours)** | **63** | **1 (2%)** | **0 / 0** | **`0.869 / 0.552 / 0.669 / 0.697 / 0.703`** | **`+0.142 / -0.198 / -0.256 / -0.267`** | **0 / 0** | **0 (never closed jaws at 270)** |
| **`high_first_s202` (ours)** | **69** | **69 (100%)** | **62 / 62** | **`0.872 / 0.554 / 0.064 / 0.000 / 0.869`** | **`+0.231 / +0.197 / -0.060 / +0.069`** | **62 / 61** | **0 of 1 failed pickup** |
| **`high_first_s101` (ours)** | **79** | **79 (100%)** | **73 / 73** | **`0.882 / 0.559 / 0.058 / 0.000 / 0.864`** | **`+0.210 / +0.212 / -0.077 / +0.171`** | **73 / 67** | **6 of 6 failed pickups** |
| **`mixed_s202` (ours)** | **74** | **73 (99%)** | **68 / 68** | **`0.869 / 0.558 / 0.067 / 0.000 / 0.801`** | **`+0.198 / +0.183 / -0.087 / +0.101`** | **68 / 67** | **1 of 1 failed pickup** |
| **`mixed_s101` (ours)** | **77** | **77 (100%)** | **71 / 71** | **`0.872 / 0.557 / 0.072 / 0.000 / 0.864`** | **`+0.216 / +0.219 / -0.030 / +0.154`** | **71 / 69** | **2 of 2 failed pickups** |
| **`low_then_high_s202` (ours)** | **19** | **12 (63%)** | **12 / 12** | **`0.782 / 0.162 / 0.396 / 0.679 / 0.692`** | **`+0.158 / +0.025 / -0.175 / -0.205`** | **12 / 4** | **8 of 8 failed pickups (`grip med 0.262 rad`)** |
| **`low_then_high_s101` (ours)** | **44** | **32 (73%)** | **27 / 27** | **`0.788 / 0.280 / 0.001 / 0.000 / 0.001`** | **`+0.170 / +0.162 / -0.097 / -0.105`** | **27 / 5** | **21 of 22 failed pickups (`grip med 0.191 rad`)** |

*\*For `reference`, shoulder lift commands match the unclipped teacher profile (`+0.18 rad` at 240-270, `-0.06 rad` at 330, `+0.13 rad` at 390-420).*

- **Up to step `240`, `low_first` tracks the teacher (`0.868 / 0.545 rad` on `s202`, `0.869 / 0.552 rad` on `s101`, vs `0.863 / 0.565 rad` for the teacher):** The approach works.
- **At step `270`, `low_first_s101` aliases the open-jaw approach end (`240`) with the post-release retreat (`420..450`):** Its requested gripper re-opens from `0.416 rad` (step `250`) to `0.669 rad` (step `270`) and `0.703 rad` (step `420`), while `shoulder_lift` pulls up to `-0.198 rad` (step `270`) and `-0.256 rad` (step `330`), retreating empty-handed on `99` of `100` placements (`0` pickups).
- **At steps `390..420`, `low_first_s202` and `low_then_high_s101` alias the set-down/release with the closed-jaw lift (`270..360`):** `low_first_s202` closes the jaws (`0.186 rad` at `270`, `0.010 rad` at `300`) and completes `24` pickups on `so101`, but at step `420` it commands `shoulder_lift = -0.156 rad` and `gripper = 0.058 rad` (max gripper angle after step `380` is `0.191 rad` vs the `0.750 rad` release requirement), holding the cube clamped shut above the target square on **`23` of its `24` pickups** (`1` success). Likewise, `low_then_high_s101` commands `gripper = 0.001 rad` at step `420` and loses **`21` of its `22` failed pickups** to the `0.750 rad` release check (`27` pickups -> `5` successes).

---

### 4. Offline loss curves (`heldout_curve.jsonl`) and 30-rollout trainer suite (`*/result.json`)

Every training run logged open-loop chunk MSE every `2,500` steps on the `10`-placement stiff (`so101`) held-out capture (`bench_pick_replace_v1_seed8_n10_appearance_placement_0a75289f941d_so101`), broken down by chunk start (`heldout_start_0` survey, `heldout_start_90` first descent where `progress = 0.188`, and `heldout_starts_180_270_360` where starts `270` and `360` have `progress = 0.564` and `0.752`), followed by `30` closed-loop rollouts (`10` poses x `3` repeats) on `so101` at `execute 30`:

| Stage and run | Steps (total) | Data in stage | Final `heldout_start_0` | Final `heldout_start_90` mean / median (`< 2.5e-4`) | Final `train_start_90` (`ratio`) | Final `heldout_starts_180_270_360` | 30-rollout `so101` (`exec 30`) succ / pick | 30-rollout closure lat med / RMS (mm) | W&B run |
|---|---|---|---|---|---|---|---|---|---|
| Fixed-square working policy | baseline | 1 square | - | `2.50e-6` / - | - | - | - | `1.70` / - | - |
| `cnn4800` (CNN baseline) | baseline | 4,800 stiff | - | `3.60e-4` / - | - | - | `6` / - (exec 90) | `5.10` / - | - |
| `first_a_s202` (1st half) | 10,000 | `A` only | `1.64e-4` | `4.76e-4` / `3.38e-4` (3/10) | `5.73e-4` (0.83x) | **`2.26e-2`** | 0 / 0 | 4.86 / 41.13 | `qigvtect` |
| `first_a_s101` (1st half) | 10,000 | `A` only | `2.21e-4` | `5.91e-4` / `3.42e-4` (2/10) | `6.22e-4` (0.95x) | **`2.46e-2`** | 0 / 0 | 6.12 / 46.77 | `jt9o1r8g` |
| `first_b_s202` (1st half) | 10,000 | `B` only | `2.50e-5` | `6.62e-4` / `2.58e-4` (5/10) | `3.29e-4` (2.01x) | `4.38e-5` | 8 / 8 | 13.62 / 16.71 | `bd0az61b` |
| `first_b_s101` (1st half) | 10,000 | `B` only | `2.50e-5` | `4.40e-4` / `2.87e-4` (4/10) | `2.95e-4` (1.49x) | `6.00e-5` | 0 / 3 | 18.60 / 18.03 | `7b971ke2` |
| `first_ab_s202` (1st half) | 10,000 | `A + B` | `9.35e-5` | `4.45e-4` / `2.81e-4` (4/10) | `6.92e-4` (0.64x) | `7.98e-5` | 23 / 23 | 8.84 / 13.16 | `2z5x0nya` |
| `first_ab_s101` (1st half) | 10,000 | `A + B` | `9.43e-5` | `4.87e-4` / `3.07e-4` (4/10) | `7.20e-4` (0.68x) | `8.43e-5` | 15 / 15 | 12.34 / 17.86 | `geuz7lr3` |
| **`low_first_s202` (2nd half)** | **20,000** | **`A + B`** | **`4.44e-5`** | **`1.70e-4` / `1.11e-4` (8/10)** | **`3.12e-4` (0.54x)** | **`5.74e-3`** | **0 / 6** | **8.58 / 10.04** | `1nfylp29` |
| **`low_first_s101` (2nd half)** | **20,000** | **`A + B`** | **`6.87e-5`** | **`2.67e-4` / `1.71e-4` (7/10)** | **`3.18e-4` (0.84x)** | **`4.48e-3`** | **0 / 0** | **8.13 / 11.83** | `8niyy1qs` |
| **`high_first_s202` (2nd half)** | **20,000** | **`A + B`** | **`3.82e-5`** | **`2.29e-4` / `2.16e-4` (7/10)** | **`4.75e-4` (0.48x)** | **`2.43e-5`** | **24 / 24** | **8.69 / 12.06** | `if0aszd8` |
| **`high_first_s101` (2nd half)** | **20,000** | **`A + B`** | **`6.02e-5`** | **`2.07e-4` / `1.96e-4` (6/10)** | **`2.85e-4` (0.73x)** | **`2.38e-5`** | **21 / 21** | **9.25 / 13.48** | `zdtk23or` |
| **`mixed_s202` (2nd half)** | **20,000** | **`A + B`** | **`4.88e-5`** | **`2.29e-4` / `1.68e-4` (6/10)** | **`4.41e-4` (0.52x)** | **`2.75e-5`** | **23 / 24** | **8.00 / 9.92** | `33bq34cy` |
| **`mixed_s101` (2nd half)** | **20,000** | **`A + B`** | **`3.71e-5`** | **`1.79e-4` / `1.68e-4` (7/10)** | **`2.81e-4` (0.64x)** | **`2.99e-5`** | **20 / 21** | **8.39 / 12.11** | `4vdcuqvz` |
| **`low_then_high_s202` (2nd half)** | **20,000** | **`B` only** | **`9.73e-6`** | **`1.94e-4` / `1.42e-4` (7/10)** | **`2.07e-4` (0.93x)** | **`6.34e-3`** | **0 / 0** | **14.99 / 13.90** | `373g8igh` |
| **`low_then_high_s101` (2nd half)** | **20,000** | **`B` only** | **`8.64e-6`** | **`2.64e-4` / `1.98e-4` (8/10)** | **`2.15e-4` (1.23x)** | **`4.17e-3`** | **0 / 0** | **10.05 / 13.85** | `id2gw013` |
| `reference`: `test_s202` (at 20k / 40k) | 40,000 | `A + B` | `3.90e-5` / `3.15e-6` | `1.34e-4` / `1.32e-4` (`1.25e-4` med, 9/10) | `1.60e-4` (0.82x) | `1.66e-5` / `8.88e-6` | 23 / 24 | 9.61 / 10.26 | Exp 58 |
| `reference`: `test_s101` (at 20k / 40k) | 40,000 | `A + B` | `3.02e-5` / `1.64e-6` | `1.97e-4` / `1.15e-4` (`8.29e-5` med, 10/10) | `1.53e-4` (0.75x) | `3.63e-5` / `1.02e-5` | 18 / 18 | 9.90 / 10.87 | Exp 58 |

The offline decomposition by chunk boundary confirms the mechanism:
- **At `start_90` (the first descent toward the cube, `progress = 0.188`, unclipped in all arms), all four 20,000-step arms converge to the same error band (`1.70e-4` to `2.67e-4` mean, `1.11e-4` to `2.16e-4` median, `ratio_start_90 = 0.48x` to `1.23x`):** There is no overfitting in any arm, and `low_first_s202` (`1.70e-4` mean, `1.11e-4` median, `8/10` poses under `2.5e-4`) actually slightly outperforms `high_first_s202` (`2.29e-4` mean, `2.16e-4` median) and `mixed_s202` (`2.29e-4` mean, `1.68e-4` median) at `start_90`.
- **At `starts_180_270_360` (which averages chunk starts `180`, `270`, and `360`), the `stats.json` progress clip puts an irreducible floor of `4.17e-3` to `6.34e-3` on `low_first` and `low_then_high`:** In `high_first` and `mixed` (`state_q99[6] = 0.9770`), `heldout_starts_180_270_360` drops to **`2.38e-5` to `2.99e-5`**. In `low_first` and `low_then_high` (`state_q99[6] = 0.5010`), `heldout_starts_180_270_360` stalls at **`4.17e-3` to `6.34e-3`** (`150x` to `240x` higher) because starts `270` and `360` both receive `norm_state[6] = +1.0`.

---

### 5. Soft-servo lift sag and the `swap_elbow` probe across `high_first`, `mixed`, `low_first`, and `low_then_high`

Following the follow-up rule from Experiment 58 (`notes/inherited-generalization-20261127.md`), we also checked continuous peak lift height, clean `30`-frame strict-grasp holds at `>= 15 mm` vs `>= 20 mm`, and the `swap_elbow` counterfactual probe (`cells/*/result.json`, which swaps `elbow_flex` between soft `kp = 6.481` and stiff `kp = 50.0` at action `100`):

| Policy (`execute 30`) | Soft `A` (`<= 10 mm`) | Soft `A` with `>= 30f` strict grasp & `>= 10 mm` lift | Soft peak lift med, all / `A` (mm) | Soft clean 30f holds `>= 10 / 15 / 18 / 20 mm` | Soft unprobed pick / succ | Soft + stiff elbow at 100 (`swap_elbow`) pick / succ | Stiff unprobed pick / succ | Stiff + soft elbow at 100 (`swap_elbow`) pick / succ (retention, verdict) |
|---|---|---|---|---|---|---|---|---|
| `reference`: `test_s202` (40k) | 80 | 80 (100%) | 21.3 / 22.7 | 67 / 67 / 61 / 42 | 42 / 38 | 88 / 77 | 75 / 69 | 68 / 53 (0.91, `present`) |
| `reference`: `test_s101` (40k) | 79 | 79 (100%) | 22.7 / 23.7 | 62 / 62 / 53 / 40 | 41 / 39 | 74 / 72 | 72 / 63 | 63 / 53 (0.88, `present`) |
| **`mixed_s202` (20k)** | **55** | **55 (100%)** | **19.5 / 23.0** | **49 / 49 / 46 / 33** | **35 / 32** | **92 / 84** | **68 / 67** | **43 / 39 (0.63, `partial`)** |
| **`mixed_s101` (20k)** | **75** | **75 (100%)** | **20.8 / 22.8** | **60 / 60 / 57 / 43** | **43 / 42** | **93 / 89** | **71 / 69** | **53 / 48 (0.75, `partial`)** |
| **`high_first_s202` (20k)** | **52** | **52 (100%)** | **17.9 / 22.0** | **48 / 48 / 43 / 34** | **35 / 33** | **90 / 88** | **62 / 61** | **40 / 33 (0.65, `partial`)** |
| **`high_first_s101` (20k)** | **69** | **69 (100%)** | **18.8 / 21.2** | **57 / 57 / 42 / 33** | **33 / 32** | **94 / 77** | **73 / 67** | **38 / 37 (0.52, `partial`)** |
| **`low_first_s202` (20k)** | **53** | **11 (21%)** | **0.4 / 1.3** | **8 / 6 / 3 / 2** | **2 / 0** | **7 / 0** | **24 / 1** | **14 / 0 (0.58, `partial`)** |
| **`low_first_s101` (20k)** | **58** | **3 (5%)** | **0.0 / 0.1** | **0 / 0 / 0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0 (n/a)** |
| **`low_then_high_s202` (20k)** | **1** | **1 (100%)** | **-0.1 / 17.6** | **1 / 1 / 0 / 0** | **0 / 0** | **0 / 0** | **12 / 4** | **0 / 0 (0.00, `absent`)** |
| **`low_then_high_s101` (20k)** | **5** | **2 (40%)** | **-0.1 / 5.7** | **2 / 2 / 1 / 1** | **0 / 0** | **3 / 0** | **27 / 5** | **2 / 0 (0.07, `absent`)** |

Three findings stand out from the continuous traces and the `swap_elbow` probe:
1. **In `high_first` and `mixed`, `100%` of soft-scene `A` successes (`52/52`, `69/69`, `55/55`, `75/75`) acquire a `30`-frame strict bilateral grasp and lift `>= 10 mm`:** Just as in Experiment 58, their gap between `A` successes (`60.5` and `65.0`) and `20 mm` pickups (`34.0` and `39.0`) is soft-elbow lift sag around the `20.0 mm` contract line (`21.2 to 23.0 mm` median peak lift on `A`). At a `15.0 mm` clean 30-frame hold bar, `high_first` averages **`52.5`** (`48` and `57`) and `mixed` averages **`54.5`** (`49` and `60`), a difference of only `2.0` placements.
2. **Stiffening only the elbow at action `100` (`swap_elbow`) on the soft scene jumps `high_first` to `90 / 88` (`s202`) and `94 / 77` (`s101`) pickups/successes, and `mixed` to `92 / 84` (`s202`) and `93 / 89` (`s101`), while `low_first` stays at `7 / 0` and `0 / 0`:** This proves that `high_first` and `mixed` both learned the soft-servo survey and approach cleanly by `20,000` steps, and confirms that `low_first`'s failure is not soft-elbow lift sag but the post-240 `progress`-clipping bug.
3. **What `40,000` steps (`reference`) bought over `20,000` steps (`mixed`):** While `mixed` at `20,000` steps already tied `reference` at `40,000` steps on unprobed soft-scene successes (`37.0` vs `38.5`), doubling from `20,000` to `40,000` steps raised soft-scene `A` successes from `65.0` (`mixed`) to `79.5` (`reference`, median approach error `5.56 mm` -> `3.63 mm`) and raised stiff-scene `swap_elbow` pickup retention from `0.632 / 0.746` (`partial`) in `mixed` (`0.645 / 0.521` in `high_first`) to `0.907 / 0.875` (`present`) in `reference`.

---

### 6. What this means for our decision, limits, lesson, and what to run next

- **What this means for the curriculum / training-order decision:**
  1. **Mixing all data from step `0` (`mixed`) is the right default:** At `20,000` steps (`half` the budget of Experiment 58), `mixed` already reaches `37.0` soft-scene successes (`68.0` stiff), matching the `40,000`-step `reference` (`38.5` soft, `66.0` stiff). Even `high_first` (which trained on narrow stiff-only data `B` for the first `10,000` steps and only saw `A + B` in the second `10,000` steps) reached `32.5` soft successes (`64.0` stiff), within `4.5` of `mixed`.
  2. **If a staged curriculum IS used, old stages must be replayed (`low_then_high` vs `low_first` on `A`) and `stats.json` must span the full task:** Dropping `A` in the second half (`low_then_high`) erased the soft-servo approach (`A` successes fell from `55.5` to `3.0`, and stiff `swap_elbow` retention fell from `0.58` to `0.00 / 0.07`).
  3. **Fix `tools/vla_finetune.py` before any future `--cut-actions` -> full-task checkpoint transfer:** When `--init-checkpoint` loads a model trained with `--cut-actions`, `state_q99[6]` (`progress`) is `C / 479` instead of `1.0`. Either `QuantileStats.from_sources` should always normalize `progress` (`state` channel `6`) over the fixed full-episode range `[0.0, 1.0]` regardless of `cut_action`, or `vla_finetune.py` must allow recomputing/updating `stats` when a cut-off checkpoint is fine-tuned on full episodes.
- **Limits of this evidence:**
  1. **The `low_first` arm's post-250 rollout scores (`0.5` stiff, `0.0` soft) are confounded by the inherited `first_a` `stats.json` progress clip (`state_q99[6] = 0.50104`):** We can read `low_first`'s approach accuracy at step `250` (`63.5` stiff `A`, `55.5` soft `A`) and its offline `start_0` / `start_90` losses (`1.70e-4` and `2.67e-4`) cleanly because `progress <= 0.501` is unclipped, but we could not observe what `low_first`'s full-task pickup and success rates would be under unclipped full-episode quantile statistics (`state_q99[6] = 0.97704`).
  2. **At `20,000` steps, `mixed` had already saturated to the `40,000`-step `reference` on task successes (`37.0` vs `38.5`):** Because `mixed` was already within `1.5` of the `40,000`-step reference, a `20,000`-step budget was not early enough in training to leave a `>= 10`-success headroom below `reference`.
  3. **Same `cap2400` (`stride 18`) vs `capture7200` (`stride 30`) frame-stride mismatch and `30 mm` teacher lift as Experiment 58, two seeds per arm, in simulation only.**
- **One general lesson:**
  When a curriculum stage trains on a subset of the state space (such as time-cut demonstrations where `progress <= 0.50`) and normalizes inputs with hard clipping (`np.clip(..., -1, 1)` on empirical quantiles), freezing those quantile statistics for a later full-horizon stage clips every new state outside the early stage's support onto the boundary (`+1.0`), creating state aliasing between mid-episode and end-of-episode actions. Normalization bounds for known bounded coordinates like episode `progress` should be set from the task contract (`[0, 1]`), not from the empirical quantiles of a truncated stage.
- **Ordered next steps:**
  1. **Fix `progress` normalization in `QuantileStats` (`src/so_arm101_v2/learning/pi05.py`) or `tools/vla_finetune.py` and re-run only the second half of `low_first` (`low_first_s202` and `low_first_s101`, `10,000` steps + cells, ~2 GPU hours):** Because `low_first`'s approach (`A = 55.5` soft, `63.5` stiff) and `start_90` loss (`1.70e-4` / `2.67e-4`) are already learned, fixing `stats.json` (or setting `state_q01[6] = 0.0, state_q99[6] = 1.0` in `QuantileStats`) and re-running the `10,000`-step second half tests whether `low_first` with unclipped `progress` matches `mixed` (`37.0` soft, `68.0` stiff) and `high_first` (`32.5` soft, `64.0` stiff). Single number to watch: `low_first` `heldout_starts_180_270_360` MSE (must drop from `5.74e-3 / 4.48e-3` to `<= 5.0e-5`) and soft-scene successes of `100` (`>= 32`).
  2. **If testing sample efficiency between training orders again, read the curve at `5,000` and `10,000` total steps rather than `20,000`:** In `first_ab_s202` and `first_ab_s101`, `10,000` steps of `A + B` already reached `23/30` and `15/30` on the stiff 30-rollout suite (`4.45e-4` and `4.87e-4` `start_90` MSE), and by `20,000` steps `mixed` (`37.0` soft, `68.0` stiff) had already caught the `40,000`-step reference (`38.5` soft, `66.0` stiff).
  3. **Carry `mixed` (`A + B` from step `0`) forward as the default recipe for multi-stage data:** Neither `high_first` (`32.5` soft, `64.0` stiff) nor `low_first` (`55.5` soft `A` vs `mixed`'s `65.0` soft `A`) beat `mixed` (`37.0` soft, `68.0` stiff), so when broad approach data (`A`) and narrow full-task data (`B`) are both available, train on `A + B` together from the start without a two-stage schedule.
