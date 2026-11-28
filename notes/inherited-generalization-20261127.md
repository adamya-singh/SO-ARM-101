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

<!-- written by OpenClaw from the queue's files, 20261128T024608; not reviewed -->
## Results (2026-11-28)

Experiment 58 (task-spooler jobs `12` to `23`, results in `artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/inherited_generalization_20261127/report.json`) tested whether a high-level skill (**Skill B**, the full 480-action pick, carry, set-down, release, and retreat task) inherits generalization to soft servos when only the low-level skill beneath it (**Skill A**, the 250-action open-jaw approach ending just before jaw closure at `CLOSURE_STEP = 250`) was trained across servo strengths.

All policies are **Action Chunking Transformer (ACT)** networks (`51,593,094` trainable parameters) that read one wrist-camera image (`256 x 256` RGB) plus the 7-number state (`6` normalized joint angles and `progress = action_index / 480`) and output a **chunk** (a sequence of `90` residual joint commands, relative to the current joint angles). **Replanning** (`execute 30` or `execute 90`) is how many actions the arm executes from a 90-action chunk before reading a new camera frame and planning again. Every policy was trained for `40,000` steps at batch size `128` (`5.12 M` training samples) and evaluated on the `100` held-out probe placements (`suite seed 31`, unseen during training) on both the **stiff scene** (`so101`, nominal position servos with proportional gain `kp = 50.0` on all joints) and the **soft scene** (`so101_servo`, measured real-arm servos where the elbow has `kp = 6.481`, damping `kv = 0.9333`, and friction `0.3`, so it settles short of its target under load).

The decision that hinges on this experiment is our data-collection rule for multi-stage robot skills: whether we can collect broad, cheap approach-only data across hardware conditions while keeping full pick-and-place demonstrations narrow (in stiff simulation only), or whether post-grasp stages (lifting and releasing) also need their own broad data or servo compensation.

---

### 1. Headline comparison and the registered decision rule (`report.json`)

In `tools/inherited_generalization_report.py`, an **A success** means the 3D jaw-to-cube offset vector `(jaw - cube)` at action `250` lies within `10 mm` (`a_tolerance_m = 0.01`) of the scripted **teacher** controller's jaw-to-cube offset on the same placement and scene. A **pickup** (`pickup_completed`) requires acquiring a **strict bilateral grasp** (both jaws pressing on opposing interior cube faces for at least `5` frames) and holding the cube at least **`20.0 mm`** (`minimum_height_gain_m = 0.02`) above its starting table height for **`30` consecutive frames** (`1.0 s`) with no **safety invalidation** (`unsafe_contact`, `command_bound_violation`, or `delta_limiter_activated`). A **success** requires completing the pickup, setting the cube back inside the target square (`2.0 mm` inside its edges) at rest with the gripper opened to at least `0.75 rad` (`minimum_gripper_act_open`) for `10` frames, and retreating the jaws at least `40.0 mm` from the cube. The transfer multiplier **`c`** is `pickups / A successes` on the stiff scene (`so101`), and **`c x A (soft)`** is the pickups predicted on the soft scene (`so101_servo`) if `success_B(x) = c * success_A(x)` held with a constant `c`.

| Group and policy | Role | Replan (`exec`) | Stiff (`so101`): A / pickups / successes | Stiff `P(pick \| A)` | Stiff approach error med (mm) | Soft (`so101_servo`): A / pickups / successes | Soft `P(pick \| A)` | `c` (stiff) | Predicted soft pickups (`c x A`) | Soft approach error med (mm) | Soft `unsafe` / `limit` frames |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `floor` (`base_act`, s202) | baseline | 30 | 90 / 87 / 87 | 0.933 | 3.94 | 1 / 0 / 0 | 0.000 | 0.967 | 0.97 | 50.91 | 364 / 912 |
| `control_s202` | baseline | 30 | 91 / 83 / 83 | 0.901 | 5.86 | 1 / 0 / 0 | 0.000 | 0.912 | 0.91 | 63.32 | 174 / 791 |
| `control_s101` | baseline | 30 | 95 / 89 / 89 | 0.916 | 4.68 | 1 / 0 / 0 | 0.000 | 0.937 | 0.94 | 56.07 | 184 / 795 |
| **`control` mean (2 seeds)** | **baseline** | **30** | **93.0 / 86.0 / 86.0** | **0.908** | **5.27** | **1.0 / 0.0 / 0.0** | **0.000** | **0.924** | **0.92** | **59.69** | **179.0 / 793.0** |
| **`test_s202` (ours)** | **ours** | **30** | **79 / 75 / 69** | **0.937** | **5.18** | **80 / 42 / 38** | **0.512** | **0.949** | **75.95** | **3.49** | **530 / 1304** |
| **`test_s101` (ours)** | **ours** | **30** | **76 / 72 / 63** | **0.934** | **6.11** | **79 / 41 / 39** | **0.519** | **0.947** | **74.84** | **3.76** | **704 / 744** |
| **`test` mean (2 seeds)** | **ours** | **30** | **77.5 / 73.5 / 66.0** | **0.935** | **5.65** | **79.5 / 41.5 / 38.5** | **0.516** | **0.948** | **75.40** | **3.63** | **617.0 / 1024.0** |
| **`test_all_s202` (ours)** | **ours** | **30** | **96 / 89 / 88** | **0.927** | **3.27** | **87 / 15 / 14** | **0.172** | **0.927** | **80.66** | **4.75** | **256 / 1145** |
| `ceiling` (`physv2_act`, s202) | baseline | 30 | 72 / 67 / 60 | 0.917 | 7.35 | 90 / 82 / 76 | 0.911 | 0.931 | 83.75 | 2.40 | 130 / 1658 |
| `floor` (`base_act`, s202) | baseline | 90 | 91 / 87 / 87 | 0.945 | 3.85 | 63 / 20 / 18 | 0.286 | 0.956 | 60.23 | 8.47 | 1111 / 3088 |
| `control_s202` | baseline | 90 | 91 / 88 / 88 | 0.956 | 3.94 | 57 / 14 / 13 | 0.193 | 0.967 | 55.12 | 9.18 | 882 / 3404 |
| `control_s101` | baseline | 90 | 94 / 90 / 90 | 0.926 | 3.60 | 57 / 13 / 12 | 0.193 | 0.957 | 54.57 | 8.93 | 518 / 3048 |
| **`control` mean (2 seeds)** | **baseline** | **90** | **92.5 / 89.0 / 89.0** | **0.941** | **3.77** | **57.0 / 13.5 / 12.5** | **0.193** | **0.962** | **54.85** | **9.05** | **700.0 / 3226.0** |
| **`test_s202` (ours)** | **ours** | **90** | **88 / 86 / 86** | **0.955** | **3.04** | **61 / 25 / 22** | **0.361** | **0.977** | **59.61** | **6.00** | **1007 / 1027** |
| **`test_s101` (ours)** | **ours** | **90** | **89 / 87 / 86** | **0.944** | **3.40** | **75 / 29 / 27** | **0.347** | **0.978** | **73.31** | **6.06** | **707 / 498** |
| **`test` mean (2 seeds)** | **ours** | **90** | **88.5 / 86.5 / 86.0** | **0.949** | **3.22** | **68.0 / 27.0 / 24.5** | **0.354** | **0.977** | **66.46** | **6.03** | **857.0 / 762.5** |
| **`test_all_s202` (ours)** | **ours** | **90** | **92 / 85 / 85** | **0.924** | **3.71** | **63 / 17 / 13** | **0.254** | **0.924** | **58.21** | **5.72** | **1002 / 658** |
| `ceiling` (`physv2_act`, s202) | baseline | 90 | 72 / 73 / 66 | 0.986 | 5.68 | 65 / 63 / 58 | 0.954 | 1.014 | 65.90 | 4.85 | 610 / 3245 |

- **The registered decision rule evaluates to `SUPPORTED`, right on the boundary (`38.5` vs `38`):** At `execute 30` on the soft scene (`so101_servo`), `test` scored `38` (`test_s202`) and `39` (`test_s101`) successes of `100`, for a two-seed mean of **`38.5`** (clearing the `>= 38` bar by `0.5`), while `control` scored **`0` and `0`** (mean **`0.0`**, below `< 20`).
- **However, the proportionality law `success_B(x) = c * success_A(x)` did not hold quantitatively (`P(pickup | A)` dropped from `0.94` to `0.51` on `test` and `0.17` on `test_all`):** On the stiff scene, `test` converted `93.7%` and `93.4%` of its `A` successes into pickups (`c = 0.949` and `0.947`). On the soft scene at `execute 30`, `test` achieved **`80` and `79` `A` successes** (median 3D approach error `3.49 mm` and `3.76 mm`, compared to `63.32 mm` and `56.07 mm` for `control`), which would predict **`75.95` and `74.84` pickups** (`75.40` mean) if `c` were constant. Instead, `test` completed **`42` and `41` pickups** (`41.5` mean, `P(pickup | A) = 0.512` and `0.519`), and `test_all_s202` achieved **`87` `A` successes** (median approach error `4.75 mm`, predicting `80.66` pickups) but completed only **`15` pickups and `14` successes** (`P(pickup | A) = 0.172`).

---

### 2. Registered predictions: what held and what failed

All five predictions registered before the run in `notes/inherited-generalization-20261127.md` (`in/note.md`) are scored below:

| # | Registered prediction | Target bar | Observed (`execute 30`, headline) | Observed (`execute 90`) | Verdict |
|---|---|---|---|---|---|
| 1 | `test` A successes on the soft scene are at least `60` of `100`, and `control` A successes are under `20` | `test >= 60`, `control < 20` | `test`: **79.5** (`80`, `79`); `control`: **1.0** (`1`, `1`) | `test`: **68.0** (`61`, `75`); `control`: **57.0** (`57`, `57`) | **HELD** (at `execute 30`; at `execute 90` `control` reaches `57.0`) |
| 2 | `test` pickups on the soft scene are within `15` of `c x A` (the hypothesis in numbers) | `\|pickups - c x A\| <= 15` | `test_s202`: `42` vs `75.95` (**-33.95**); `test_s101`: `41` vs `74.84` (**-33.84**); mean **-33.90** | `test_s202`: `25` vs `59.61` (**-34.61**); `test_s101`: `29` vs `73.31` (**-44.31**) | **FAILED** |
| 3 | Decision rule: `test` successes on the soft scene at least `38`; `control` under `20` (mean of 2 seeds, `execute 30`) | `test >= 38`, `control < 20` | `test`: **38.5** (`38`, `39`); `control`: **0.0** (`0`, `0`) -> `SUPPORTED` | `test`: **24.5** (`22`, `27`); `control`: **12.5** (`13`, `12`) | **HELD** |
| 4 | `test` on the stiff scene keeps at least `70` successes (adding cut-off data does not break the trained case) | `test >= 70` on `so101` | `test`: **66.0** (`69`, `63`; pickups **73.5**: `75`, `72`) | `test`: **86.0** (`86`, `86`; pickups **86.5**: `86`, `87`) | **FAILED** at `execute 30` (`66.0 < 70`; **HELD** at `execute 90` with `86.0`) |
| 5 | `test_all` scores at least as high as `test` on the soft scene | `test_all >= test` on `so101_servo` | `test_all`: **14.0** (`15` pickups, `87` A) vs `test`: **38.5** (`41.5` pickups, `79.5` A) | `test_all`: **13.0** (`17` pickups, `63` A) vs `test`: **24.5** (`27.0` pickups, `68.0` A) | **FAILED** |

Plain summary of which predictions failed and why:
- **Prediction 2 failed** (`41.5` soft pickups vs `75.40` predicted at `execute 30`, off by `33.90` against the `15` margin) because `P(pickup | A)` is not invariant across servo strengths when the lift is only trained on stiff servos (`0.516` on soft vs `0.935` on stiff).
- **Prediction 4 failed at `execute 30`** (`66.0` mean stiff successes, `69` and `63`, against the `70` bar, though `test` kept `73.5` stiff pickups at `execute 30` and `86.0` stiff successes at `execute 90`) because `cap2400` was captured at `row_stride = 18` rather than `30` (see Section 5).
- **Prediction 5 failed** (`test_all` got `14` soft successes and `15` pickups at `execute 30`, vs `38.5` and `41.5` for `test`) even though `test_all` achieved the best approach on both scenes (`96` `A` on stiff, `87` `A` on soft), because `test_all`'s exact stride-30 stiff lift commands settled at `19.0 mm` median peak height on the soft elbow, just `1.0 mm` under the `20.0 mm` pickup threshold (see Sections 3 and 5).

---

### 3. Why `P(pickup | A)` dropped on soft servos: `100%` of `A` successes grasped and lifted, but the uncompensated soft elbow sagged around the `20.0 mm` contract line

To find out why `test` missed pickup on `39` of `80` (`test_s202`) and `38` of `79` (`test_s101`) `A` successes on the soft scene at `execute 30`, and why `test_all_s202` missed pickup on `72` of `87` `A` successes, we inspected the per-action trajectories in `cells/*/trace_control.npz` and `rows_control.json` against the pickup evaluator in `src/so_arm101_v2/contracts/task.py` (`evaluate_task_step`).

In `task.py`, `pickup_completed` requires `30` consecutive frames where `not invalidated`, `strict_bilateral_grasp == True`, and `cube_height_gain_m >= 0.020` (`20.0 mm`). Breaking down the `100` episodes of each cell by the maximum height `h` at which the policy maintained a `30`-frame strict bilateral grasp reveals what actually happened after step `250`:

| Policy and replan interval | Scene | `A` successes (`<= 10 mm`) | `A` with `>= 30` strict-grasp frames & `>= 10 mm` lift | Peak lift height median: all / `A` / `A` failed pickup (mm) | Clean (`~inv`) 30-frame strict-grasp holds at `>= 10 / >= 15 / >= 18 / >= 20 mm` | Breakdown of `A` successes that failed `pickup_completed` |
|---|---|---|---|---|---|---|
| `teacher` (scripted) | `so101` (stiff) | 100 | 100 | 30.0 / 30.0 / - | 100 / 100 / 100 / 100 | 0 failed |
| `teacher` (servo-compensated) | `so101_servo` (soft) | 100 | 100 | 32.3 / 32.3 / - | 100 / 100 / 100 / 100 | 0 failed |
| `floor` (`base_act`), exec 30 | `so101` (stiff) | 90 | 89 | 31.3 / 31.3 / 30.8 | 87 / 87 / 87 / 87 | 6 total: `5` invalidated (lifted `>= 20 mm`), `1` lift `< 10 mm` |
| `floor` (`base_act`), exec 30 | `so101_servo` (soft) | 1 | 0 | -0.1 / 3.3 / 3.3 | 0 / 0 / 0 / 0 | 1 total: `1` unsafe contact before step 250 (`< 10 mm`) |
| `control_s202`, exec 30 | `so101_servo` (soft) | 1 | 0 | -0.1 / 3.4 / 3.4 | 0 / 0 / 0 / 0 | 1 total: `1` unsafe contact before step 250 (`< 10 mm`) |
| `control_s101`, exec 30 | `so101_servo` (soft) | 1 | 0 | -0.1 / 3.7 / 3.7 | 0 / 0 / 0 / 0 | 1 total: `1` unsafe contact before step 250 (`< 10 mm`) |
| **`test_s202` (ours), exec 30** | **`so101_servo` (soft)** | **80** | **80 (`100%`)** | **21.3 / 22.7 / 19.7** | **67 / 67 / 61 / 42** | **39 total: `25` clean short lift (`15-20 mm`), `10` inv with `>= 20 mm` lift, `4` inv with `15-20 mm` lift, `0` `< 10 mm`** |
| **`test_s101` (ours), exec 30** | **`so101_servo` (soft)** | **79** | **79 (`100%`)** | **22.7 / 23.7 / 19.6** | **62 / 62 / 53 / 40** | **38 total: `20` clean short lift (`15-20 mm`), `13` inv with `>= 20 mm` lift, `5` inv with `15-20 mm` lift, `0` `< 10 mm`** |
| **`test_all_s202` (ours), exec 30** | **`so101_servo` (soft)** | **87** | **87 (`100%`)** | **18.6 / 19.0 / 18.5** | **67 / 66 / 37 / 14** | **72 total: `53` clean short lift (`52` at `15-20 mm`, `1` at `10-15 mm`), `6` inv with `>= 20 mm` lift, `13` inv with `10-20 mm` lift, `0` `< 10 mm`** |
| `ceiling` (`physv2_act`), exec 30 | `so101_servo` (soft) | 90 | 89 (`98.9%`) | 28.3 / 28.5 / 25.7 | 76 / 76 / 76 / 76 | 8 total: `6` inv with `>= 20 mm` lift, `1` inv with `15-20 mm` lift, `1` `< 10 mm` |
| `floor` (`base_act`), exec 90 | `so101_servo` (soft) | 63 | 60 (`95.2%`) | 18.2 / 19.4 / 18.4 | 35 / 35 / 32 / 19 | 45 total: `15` clean short lift (`15-20 mm`), `4` inv with `>= 20 mm` lift, `23` inv with `10-20 mm` lift, `3` `< 10 mm` |
| **`test_s202` (ours), exec 90** | **`so101_servo` (soft)** | **61** | **60 (`98.4%`)** | **18.0 / 19.6 / 18.3** | **58 / 58 / 37 / 22** | **39 total: `35` clean short lift (`15-20 mm`), `0` inv with `>= 20 mm`, `3` inv with `10-20 mm`, `1` `< 10 mm`** |
| **`test_s101` (ours), exec 90** | **`so101_servo` (soft)** | **75** | **72 (`96.0%`)** | **18.6 / 19.4 / 18.2** | **70 / 70 / 46 / 27** | **49 total: `42` clean short lift (`15-20 mm`), `1` inv with `>= 20 mm`, `3` inv with `10-20 mm`, `3` `< 10 mm`** |
| **`test_all_s202` (ours), exec 90** | **`so101_servo` (soft)** | **63** | **62 (`98.4%`)** | **18.3 / 19.2 / 18.4** | **65 / 60 / 37 / 13** | **47 total: `40` clean short lift (`10-20 mm`), `1` inv with `>= 20 mm`, `5` inv with `10-20 mm`, `1` `< 10 mm`** |
| `ceiling` (`physv2_act`), exec 90 | `so101_servo` (soft) | 65 | 64 (`98.5%`) | 25.9 / 27.3 / 22.1 | 58 / 58 / 58 / 58 | 3 total: `2` inv with `>= 20 mm` lift, `1` `< 10 mm` |

Reading the trajectories in `trace_control.npz` explains the entire soft-scene gap:
1. **Grasp acquisition and lifting DO inherit `100%` of the time from Skill A:** At `execute 30` on the soft scene (`so101_servo`), **every single placement where `test` or `test_all` landed within `10 mm` at step 250 (`80 of 80` in `test_s202`, `79 of 79` in `test_s101`, and `87 of 87` in `test_all_s202`) successfully closed the jaws on the cube, acquired a strict bilateral grasp for at least `30` frames, and lifted the cube at least `10.0 mm` off the table** (`< 10 mm = 0` in all three runs).
2. **What does NOT inherit is servo-gain compensation during the lift (`actions 270 to 350`):** In `manifest.json`, the scripted teacher's target lift height is `lift_command_m = 0.031` (`30.04 mm` median peak cube height on stiff servos `so101`). On the soft scene (`so101_servo`), where the elbow servo has `kp = 6.481` instead of `50.0`, the teacher in `capture7200` uses integral servo compensation (`"servo": {"compensation": ...}`) and pulls the requested elbow command from `+0.899` at action `300` down to `+0.657` at action `330` (a `-0.242` change in normalized units) to reach `32.33 mm` lift height. On the stiff scene (`so101`), the teacher only pulls the elbow from `+0.971` to `+0.857` (a `-0.114` change) to reach `30.04 mm`.
3. **Because `--cut-actions 250` masks out all target actions at or after step `250` in `capture7200`, `test` and `test_all` never saw a servo-compensated lift:** During the lift (`actions 300 to 350`), `test` and `test_all` issue stiff-servo lift commands (`requested` elbow `+0.935`, `+0.911`, and `+0.924` at step `330` on `so101_servo`, vs `+0.782` for `ceiling`). Under the weight of the arm and cube, the soft elbow sags by **`11.1 to 14.5 mm`** relative to the stiff scene across every policy trained only on stiff lifts (`test_s202_exec30`: `37.1 mm` on stiff to `22.7 mm` on soft; `test_s101_exec30`: `38.2 mm` to `23.7 mm`; `test_all_s202_exec30`: `30.6 mm` to `19.0 mm`; at `execute 90`, `30.5-31.0 mm` on stiff to `19.2-19.6 mm` on soft).
4. **That `11 to 15 mm` soft-elbow sag drops a `30 mm` stiff lift right onto the `20.0 mm` contract boundary:** Among the `A` successes on `so101_servo` that failed `pickup_completed` at `execute 30`, **`25 of 39` (`test_s202`), `20 of 38` (`test_s101`), and `53 of 72` (`test_all_s202`) were completely clean (`invalidated == False`) 30-frame strict-grasp lifts whose peak height landed between `10 mm` and `20 mm`** (median peak lift `19.7 mm`, `19.6 mm`, and `18.5 mm`), missing the `20.0 mm` contract cutoff by roughly `1 to 2 mm`. Lowering the contract height bar from `20.0 mm` to `15.0 mm` (while still requiring `30` consecutive frames of strict bilateral grasp and zero safety violations) lifts clean pickups on `so101_servo` at `execute 30` to **`67` (`test_s202`), `62` (`test_s101`), and `66` (`test_all_s202`)**, matching `c x A` within `8 to 15` placements! The remaining `14` (`test_s202`), `18` (`test_s101`), and `19` (`test_all_s202`) failed pickups among `A` successes were invalidated by pre-grasp `delta_limiter_activated` frames (`10`, `13`, and `13` episodes) or post-grasp `unsafe_contact` frames (`4`, `6`, and `6` episodes).

---

### 4. Direct causal check: the `swap_elbow` probe (`cells/*/result.json`)

Every cell also ran the `swap_elbow` counterfactual probe (`src/so_arm101_v2/simulation/probes.py`), which switches **only** the elbow joint (`elbow_flex`) at action `100` from soft (`kp = 6.481, kv = 0.9333, friction = 0.3`) to stiff (`kp = 50.0, kv = 4.66067, friction = 0.1`) on `so101_servo`, and from stiff to soft on `so101`, leaving all other joints and scene parameters untouched:

| Policy | Replan (`exec`) | Stiff scene (`so101`) unprobed pickups / successes | Stiff scene + `swap_elbow` (elbow made **soft** at step 100): pickups / successes (retention, verdict) | Soft scene (`so101_servo`) unprobed pickups / successes | Soft scene + `swap_elbow` (elbow made **stiff** at step 100): pickups / successes (`limit_frames`) |
|---|---|---|---|---|---|
| `floor` (`base_act`) | 30 | 87 / 87 | 2 / 0 (`0.023`, `absent`) | 0 / 0 | 13 / 11 (`58`) |
| `control_s202` | 30 | 83 / 83 | 0 / 0 (`0.000`, `absent`) | 0 / 0 | 4 / 1 (`0`) |
| `control_s101` | 30 | 89 / 89 | 1 / 0 (`0.011`, `absent`) | 0 / 0 | 10 / 8 (`0`) |
| **`test_s202` (ours)** | **30** | **75 / 69** | **68 / 53 (`0.907`, `present`)** | **42 / 38** | **88 / 77 (`0`)** |
| **`test_s101` (ours)** | **30** | **72 / 63** | **63 / 53 (`0.875`, `present`)** | **41 / 39** | **74 / 72 (`0`)** |
| **`test_all_s202` (ours)** | **30** | **89 / 88** | **45 / 39 (`0.506`, `partial`)** | **15 / 14** | **91 / 89 (`0`)** |
| `ceiling` (`physv2_act`) | 30 | 67 / 60 | 59 / 36 (`0.881`, `present`) | 82 / 76 | 85 / 75 (`320`) |
| `floor` (`base_act`) | 90 | 87 / 87 | 35 / 32 (`0.402`, `absent`) | 20 / 18 | 72 / 62 (`39`) |
| `control_s202` | 90 | 88 / 88 | 36 / 34 (`0.409`, `absent`) | 14 / 13 | 65 / 55 (`78`) |
| `control_s101` | 90 | 90 / 90 | 31 / 29 (`0.344`, `absent`) | 13 / 12 | 67 / 52 (`0`) |
| **`test_s202` (ours)** | **90** | **86 / 86** | **38 / 35 (`0.442`, `absent`)** | **25 / 22** | **70 / 70 (`266`)** |
| **`test_s101` (ours)** | **90** | **87 / 86** | **32 / 29 (`0.368`, `absent`)** | **29 / 27** | **77 / 77 (`0`)** |
| **`test_all_s202` (ours)** | **90** | **85 / 85** | **34 / 29 (`0.400`, `absent`)** | **17 / 13** | **72 / 70 (`0`)** |
| `ceiling` (`physv2_act`) | 90 | 73 / 66 | 62 / 41 (`0.849`, `present`) | 63 / 58 | 71 / 58 (`1200`) |

This bidirectional probe confirms both halves of our diagnosis:
- **On the soft scene (`so101_servo`) at `execute 30`, stiffening only the elbow at action `100` (`swap_elbow`) makes `test_all_s202` jump from `15` pickups (`14` successes) to `91` pickups (`89` successes), `test_s202` from `42 / 38` to `88 / 77`, and `test_s101` from `41 / 39` to `74 / 72`, while reducing `limit_frames` from `744-1304` to `0`:** Because `test` and `test_all` already learned the soft-servo survey pose (`actions 0 to 90`) and approach (`actions 90 to 249`), giving them a stiff elbow for the lift removes the `11-15 mm` lift sag and immediately recovers ceiling-level performance (`72 to 89` successes of `100`). Meanwhile, `control` stays at `4` and `10` pickups (`1` and `8` successes) because it had already drifted `40-43 mm` laterally on the soft survey pose before action `100`.
- **On the stiff scene (`so101`) at `execute 30`, softening the elbow at action `100` (`swap_elbow`) is survived by `test` (`0.907` and `0.875` pickup retention, `present`, matching `ceiling`'s `0.881`) and destroys `floor` (`0.023`) and `control` (`0.000` and `0.011`):** Approach-only training across servo strengths (`actions 0 to 249`) is sufficient to teach the policy the `swap_elbow` motor skill at `execute 30` (`verdict: "present"`).

---

### 5. Why `test` beat `test_all` on the soft scene (`38.5` vs `14`) and dipped to `66.0` on the stiff scene at `execute 30`: the `cap2400` (`stride 18`) vs `cap4800` (`stride 30`) frame-stride mismatch

Reading the training manifests (`train_manifest.path` -> `manifest.json`) via `in/pcread` uncovered an unnoted difference between the training captures that explains both why Prediction 4 failed at `execute 30` (`66.0 < 70` on `so101`) and why Prediction 5 failed (`test_all` `14` vs `test` `38.5` on `so101_servo`):

| Capture directory | Episodes used | Stored `row_stride` | Stored frames per episode | Stored action indices `< 250` | Stored action indices `>= 250` | `execute 30` replanning steps (`0, 30, ..., 450`) present in capture |
|---|---|---|---|---|---|---|
| `N24` (`so101/cap2400`) | 2,400 (whole in `control`, `test`, `test_all`, `floor`) | **18** | 27 (`64,800` total) | `0, 18, 36, 54, 72, 90, 108, 126, 144, 162, 180, 198, 216, 234` (14 frames) | `252, 270, 288, 306, 324, 342, 360, 378, 396, 414, 432, 450, 468` (13 frames) | **Only `0, 90, 180, 270, 360, 450`** (missing `30, 60, 120, 150, 210, 240, 300, 330, 390, 420`) |
| `N48` (`so101/cap4800`) | 4,800 (cut at 250 in `control`; whole in `test_all`, `floor`) | **30** | 16 (`76,800` whole; `43,200` cut at 250) | `0, 30, 60, 90, 120, 150, 180, 210, 240` (9 frames) | `270, 300, 330, 360, 390, 420, 450` (7 frames, masked out when cut at 250) | **All 16 steps (`0, 30, 60, ..., 450`)** when whole; **`0..240` only** when cut at 250 |
| `VCAP` (`physics_v2/capture7200`) | 4,800 (`test`) or 7,143 (`test_all`, `ceiling`) | **30** | 16 (`114,288` whole; `43,200` or `64,287` cut at 250) | `0, 30, 60, 90, 120, 150, 180, 210, 240` (9 frames) | `270, 300, 330, 360, 390, 420, 450` (7 frames, masked out when cut at 250) | **`0, 30, 60, 90, 120, 150, 180, 210, 240` only** when cut at 250 |

Because ACT receives `progress = action_index / 480` as an explicit state input, the difference between `row_stride = 18` (`cap2400`) and `row_stride = 30` (`cap4800` and `capture7200`) has three direct consequences whenever a policy replans every `30` actions (`execute 30`):
1. **Why `test` dipped from `86.0` (`execute 90`) to `66.0` (`execute 30`) on the stiff scene (`so101`), while `test_all` scored `88.0`:**
   - At `execute 90` (`0, 90, 180, 270, 360, 450`), every replanning boundary is a multiple of `18` (`lcm(18, 30) = 90`), so `cap2400` provides `2,400` stiff-servo training frames at every boundary, and `test` scores **`86` and `86` successes** (`88` and `89` `A` successes, `3.04 mm` and `3.40 mm` median approach error).
   - At `execute 30`, the intermediate approach steps `30, 60, 120, 150, 210, 240` are **not** multiples of `18`. In `test` (`cap2400` whole + `capture7200` cut at 250), **`cap2400` has zero frames at `30, 60, 120, 150, 210, 240`**, so `100%` of the training frames at those `progress` values came from `capture7200` (where the teacher compensates for soft servos on `so101_servo`). When `test` runs at `execute 30` on the stiff scene (`so101`), those soft-compensated intermediate updates keep the jaws too high (`dz > +6.0 mm` at step 250 on `17` placements in `test_s202_exec30` and `23` in `test_s101_exec30`, vs only `3` in `test_all_s202_exec30` which has `cap4800`'s `4,800` stiff frames at stride `30`), reducing `so101` `A` successes from `88.5` (`execute 90`) to `77.5` (`execute 30`) and `pickups` to `73.5` (`75` and `72`).
   - Then, during the post-pickup release (`actions 390 to 420`), `cap2400` (`stride 18`) has frames at `378, 396, 414, 432` but **none at `390` or `420`**. On `so101` at `execute 30`, `test_s202` lost **`6` episodes** (`75` pickups -> `69` successes) and `test_s101` lost **`8` of `9` episodes** (`72` pickups -> `63` successes) where the arm completed a clean pickup, placed the cube inside the square (`final_footprint_inside = True`), and retreated `57.5 to 86.4 mm`, but stopped opening the gripper at **`0.634 to 0.749 rad`** (just below the `0.75 rad` `minimum_gripper_act_open` threshold). In `test_all_s202_exec30` (which includes `cap4800` whole at stride `30`), `0` episodes failed release (`89` pickups -> `88` successes).
2. **Why `test` lifted `3.7 to 4.7 mm` higher than `test_all` at `execute 30` (and therefore beat `test_all` `38.5` vs `14` at the `20.0 mm` soft-scene bar):**
   - After step `250`, `test` and `control` only have `cap2400` (`stride 18`), which has frames at `270, 288, 306, 324, 342` and **no frames at `300` or `330`**. When `execute 30` replans at `300` and `330`, interpolating across the stride-18 lift frames causes all four `cap2400`-only post-250 runs (`control_s202`, `control_s101`, `test_s202`, `test_s101`) to command an extra upward pull at step `330`, overshooting the stiff teacher's `30.04 mm` lift on `so101` to **`34.8 mm` (`control_s202`), `36.4 mm` (`control_s101`), `36.0 mm` (`test_s202`), and `38.1 mm` (`test_s101`)** (whereas at `execute 90` all four lift to **`30.1 to 31.0 mm`** on `so101`).
   - By contrast, `test_all_s202` (and `floor` `base_act`) includes `cap4800` (`stride 30`) after step `250`, which has `4,800` exact training frames at `action_index = 300` and `330` where the stiff lift has already leveled off. Thus `test_all_s202_exec30` faithfully reproduces the stiff teacher's **`30.6 mm`** lift on `so101` (`31.3 mm` for `base_act_exec30`).
   - When transferred to the soft elbow (`so101_servo`), where every stiff-trained lift loses `11 to 15 mm` of height, `test_all_s202_exec30`'s faithful `30.6 mm` stiff lift sags by `11.6 mm` to **`19.0 mm` median among `A` successes (`18.6 mm` overall)**, landing `1.0 mm` below the `20.0 mm` contract cutoff (`15` pickups at `>= 20 mm`, vs `66` clean 30-frame holds at `>= 15 mm`). Meanwhile, `test_s202_exec30` and `test_s101_exec30`'s stride-18 overshot stiff lifts (`37.1 mm` and `38.2 mm` on `A`) sag by `14.4 mm` and `14.5 mm` to **`22.7 mm` and `23.7 mm` median among `A` successes (`21.3 mm` and `22.7 mm` overall)**, carrying `42` and `41` episodes over the `20.0 mm` bar!

---

### 6. Offline loss curves (`heldout_curve.jsonl`) and 30-rollout trainer suite (`*/result.json`)

Every training run logged open-loop chunk mean-squared error (MSE, in normalized action units where `1.0 = pi rad = 180 deg`) every `2,500` steps on the 10-placement stiff (`so101`) held-out capture (`bench_pick_replace_v1_seed8_n10_appearance_placement_0a75289f941d_so101`), decomposed by chunk start (`start_0` survey, `start_90` first descent, `starts_180_270_360` closure/lift/set-down), followed by `30` closed-loop rollouts (`10` poses x `3` repeats) on `so101` at `execute 30`:

| Run (`40,000` steps, batch `128`) | Total candidate frames (`epochs`) | Step 10k / 20k / 40k `heldout_start_90` mean | Final `heldout_start_90` median (`poses < 2.5e-4`) | Final `start_90` RMS (deg) | Final `train_start_90` (`ratio_start_90`) | Final `heldout_start_0` / `starts_180_270_360` | 30-rollout `so101` (`exec 30`) successes / pickups | 30-rollout closure lateral med / RMS (mm) | Step 179 -> 250 `correction_mm` (`not_descended`) |
|---|---|---|---|---|---|---|---|---|---|
| Fixed-square working policy (baseline) | single square | - / - / 2.50e-6 | - | 0.28 | - | - | - | 1.70 / - | - |
| `cnn4800` (CNN baseline) | 76,800 | - / - / 3.60e-4 | - | 3.42 | - | - | 6 / - (exec 90) | 5.10 / - | - |
| `floor` (`base_act`, s202) | 141,600 (36.2) | 1.20e-4 / 1.66e-4 / 1.31e-4 | 1.01e-4 (8/10) | 2.06 | 9.27e-5 (1.41x) | 9.41e-7 / 5.85e-6 | 25 / 25 (27/27 at 90) | 3.82 / 4.74 | +2.65 (2) |
| `control_s202` (baseline) | 108,000 (47.4) | 2.84e-4 / 1.95e-4 / 7.70e-5 | 4.33e-5 (10/10) | 1.58 | 1.95e-4 (0.39x) | 1.18e-6 / 1.04e-5 | 27 / 27 | 2.43 / 3.35 | +1.44 (0) |
| `control_s101` (baseline) | 108,000 (47.4) | 4.79e-4 / 1.58e-4 / 1.31e-4 | 8.39e-5 (8/10) | 2.06 | 5.66e-5 (2.31x) | 6.60e-7 / 7.75e-6 | 20 / 24 | 3.92 / 4.05 | +0.99 (3) |
| **`test_s202` (ours)** | **108,000 (47.4)** | **4.73e-4 / 1.34e-4 / 1.32e-4** | **1.25e-4 (9/10)** | **2.07** | **1.60e-4 (0.82x)** | **3.15e-6 / 8.88e-6** | **23 / 24** | **9.61 / 10.26** | **-1.23 (3)** |
| **`test_s101` (ours)** | **108,000 (47.4)** | **3.78e-4 / 1.97e-4 / 1.15e-4** | **8.29e-5 (10/10)** | **1.93** | **1.53e-4 (0.75x)** | **1.64e-6 / 1.02e-5** | **18 / 18** | **9.90 / 10.87** | **-2.19 (9)** |
| **`test_all_s202` (ours)** | **205,887 (24.9)** | **3.87e-4 / 3.62e-4 / 1.25e-4** | **7.06e-5 (8/10)** | **2.02** | **4.45e-4 (0.28x)** | **1.12e-6 / 7.27e-6** | **27 / 27** | **5.30 / 6.48** | **-1.61 (0)** |
| `ceiling` (`physv2_act`, s202) | 114,288 (44.8) | 4.79e-4 / 3.79e-4 / 3.42e-4 | 2.11e-4 (6/10) | 3.33 | 2.96e-4 (1.16x) | 2.35e-4 / 1.54e-4 | 21 / 24 (18/18 at 90) | 6.15 / 36.06 | +5.10 (0) |

- **No memorization on any run (`ratio_start_90` between `0.28x` and `2.31x`):** All five new runs converged smoothly to `heldout_start_90` mean MSE between `7.70e-5` and `1.32e-4` (`1.58 deg` to `2.07 deg` RMS joint error) and `starts_180_270_360` MSE between `7.27e-6` and `1.04e-5` on the stiff held-out capture, matching `floor` (`1.31e-4` and `5.85e-6`).
- **Offline loss at multiples of 90 (`0, 90, 180, 270, 360`) is identical between `test` and `test_all`, confirming that `test`'s stiff-scene dip at `execute 30` comes from the unstored intermediate steps (`30, 60, 120, 150, 210, 240`):** At step `90` and `180/270/360`, `test_s202` (`1.32e-4`, `8.88e-6`) and `test_s101` (`1.15e-4`, `1.02e-5`) are indistinguishable from `test_all_s202` (`1.25e-4`, `7.27e-6`). Yet in the 30-rollout `execute 30` evaluation on `so101`, `test_s202` and `test_s101` show negative step-179-to-250 correction (`-1.23 mm` and `-2.19 mm`, with `3` and `9` `not_descended` rollouts where `dz = +10.2 to +16.2 mm` on `pose_003`, `pose_006`, `pose_009`), whereas `test_all_s202` (which has `cap4800`'s stride-30 stiff frames at `180, 210, 240`) has `0` `not_descended` rollouts, `5.30 mm` median closure error, and `27 of 30` successes.

---

### 7. What this means for our decision, limits, lesson, and what to run next

- **What this means for the curriculum / data-collection decision:**
  1. **Spatial and motor generalization of the approach (`Skill A`) transfers cleanly to grasp acquisition (`100%` of `A` successes on soft servos grasp for `>= 30` frames and lift `>= 10 mm`), so broad approach-only data DOES eliminate the need for broad grasp-alignment data:** Without approach-only data across servo strengths (`control` and `floor`), the arm misses the cube by `50.9 to 63.3 mm` at `execute 30` on soft servos and gets `0` pickups of `100`. With cut-off approach data (`actions 0 to 249`), `test` and `test_all` land within `3.49 to 4.75 mm` median error (`79 to 87` `A` successes of `100`) and acquire a 30-frame strict bilateral grasp on **every single one** of those `A` successes.
  2. **However, `success_B(x) = c * success_A(x)` fails whenever executing `Skill B` after the cut (`>= 250`) still depends physically on the variable `x` (here, elbow stiffness during the lift):** Because lifting the cube `20.0 mm` against gravity requires twice the elbow pull on a soft servo (`-0.242` vs `-0.114` normalized units), a policy whose post-250 training only saw a `30.0 mm` stiff-servo lift sags by `11 to 15 mm` on the soft elbow (`18.5 to 23.7 mm` peak height), losing half (`test`, `41.5` vs `75.4` predicted) to four-fifths (`test_all`, `15` vs `80.7` predicted) of its pickups at the strict `20.0 mm` contract boundary.
  3. **Practical training rule:** Broad, cheap approach-only data (`actions 0 to 249`) is sufficient to get the jaws onto the cube and acquire a strict grasp on soft servos, **provided** the narrow whole-task demonstrations (`Skill B`) command enough lift margin (`100 mm` high-lift scene `so101_servo_lift100_rel30` from Experiment 48/51, where a `12 mm` soft-elbow sag still leaves the cube `> 85 mm` above the table, far above the `20.0 mm` contract bar) OR include a small amount of soft-servo lift data.
- **Limits of this evidence:**
  1. **Frame-stride confound between `cap2400` (`stride 18`) and `cap4800` / `capture7200` (`stride 30`):** Although `test` and `control` are matched to each other (`cap2400` whole + `4,800` stride-30 cut-off episodes), `cap2400` has no stored frames at `30, 60, 120, 150, 210, 240, 300, 330, 390, 420`. At `execute 30`, that stride mismatch hurt `test` on the stiff scene (`66.0` vs `86.0` at `execute 90`) and accidentally boosted `test`'s lift height by `+4 to +6 mm` over `test_all`, which is the only reason `test` cleared `38` on the soft scene (`38.5`) while `test_all` scored `14`.
  2. **Two training seeds (`202` and `101`) for `test` and `control`, one seed (`202`) for `test_all`, `floor`, and `ceiling`, in simulation only:** No physical-arm rollouts were run in this experiment.
  3. **Unequal whole-demonstration budgets between `test` (`2,400`) and `floor` / `ceiling` (`7,200` / `7,143`):** `floor` and `ceiling` bracket the result, while `test_all` (`7,200` whole + `7,143` cut) matches `floor`'s whole-demonstration count.
- **One general lesson:**
  When testing whether Stage B inherits generalization from Stage A (`success_B(x) = c * success_A(x)`), check whether Stage B's own physical execution still depends on `x`, and inspect the continuous physical measurement (`cube_height_gain_m`) rather than only the binary pass/fail count (`pickup_completed`). Here, a binary reading of `test_all` (`87` `A` successes -> `15` pickups) looks like a catastrophic grasp failure, whereas the continuous trace shows that `87 of 87` `A` successes grasped and lifted the cube to a median of `19.0 mm`, missing a `20.0 mm` step-function threshold by `1.0 mm` due to soft-elbow sag.
- **Ordered next steps:**
  1. **Check Experiment 59 (`training_order_20261127`, currently queued as jobs `25` to `49`) for the same `cap2400` (`stride 18`) vs `capture7200` (`stride 30`) effect and read both `20 mm` and `15 mm` lift holds:** Experiment 59 uses the exact same `cap2400` (`N24`) and `capture7200` (`VCAP`) pair at `execute 30`. When reading Experiment 59's `low_first`, `high_first`, `mixed`, and `low_then_high` arms, check median lift height and `15 mm` clean holds alongside `20 mm` contract pickups so a `1 to 2 mm` lift-height shift between training orders is not misread as an approach or grasp difference.
  2. **Re-run the `test` vs `control` inheritance test using the `100 mm` high-lift stiff demonstrations (or `cap4800` stride-30 whole demonstrations split `2,400 / 2,400`) as the narrow `Skill B` data:** With a `100 mm` teacher lift (`lift_command_m = 0.100`, as in Experiment 48/51/56), a `12 to 15 mm` soft-elbow sag during the lift still leaves the cube `> 80 mm` high (well above the `20.0 mm` pickup threshold), isolating whether `P(pickup | A)` on soft servos rises from `0.51` (`test`) and `0.17` (`test_all`) to `>= 0.90` (`c x A` within `10`) without any soft-servo lift demonstrations. Single number to watch: `P(pickup | A)` on `so101_servo` at `execute 30` (target: `>= 0.85`, soft successes `>= 65` of `100`).
  3. **Test cutting at `action 330` (`--cut-actions 330`, after the lift reaches peak height) vs `action 250` (`--cut-actions 250`, before jaw closure):** If narrow `30 mm`-lift demonstrations are kept, moving the cut from `250` to `330` includes the `50`-step grasp-and-lift in the broad capture while leaving carry, set-down, release, and retreat narrow, directly testing whether `P(pickup | A)` on `test_all` jumps from `0.17` (`15/87`) to `>= 0.85` (`>= 74/87`).
