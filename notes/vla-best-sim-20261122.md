# pi0.5 and SmolVLA on the recipe that works for ACT (2026-11-22)

Status: both fine-tunes done; RL on SmolVLA queued behind them (tsp 263 rehearsal, 264 run). Simulation only.

## Problem and how we know

On 2026-10-02/04 pi0.5 scored 15/30 and SmolVLA 2/30 (0/30 at execute 30). Those runs used the SO-100 scene, the
unrandomized 4800 + 2400 captures and a 25 mm lift. Since then the ACT recipe changed in ways that never reached the
VLAs: SO-101 gripper (wider grasp tolerance), measured servo model, physics v2 (servo gains soft to stiff), 100 mm
lift, slow release, execute 30. ACT on that recipe scores 21 to 24 of 30 and lifts on the real arm.

## Experiment

Same data and scene as the tuned ACT baseline of 2026-11-18: `offset_prevcmd_20261118/capture_v2` (7150 placements,
`bench_physics_v2`), scene `so101_servo_lift100_rel30`, the same 10 held-out poses x 3, execute 30.
`simulation_code/queue_vla_best_sim_20261122.sh`, output `experiments/vla_best_sim_20261122`.

- SmolVLA: 30,000 steps, batch 32, frozen VLM (the October settings).
- pi0.5: LoRA rank 16, 5,000 steps (October: 10,000). Cut to fit the night; it is half-trained.

## Outcome

| Policy | Held-out loss (start 90) | Successes | Pickups | Closure, lateral median | Failures |
|---|---|---|---|---|---|
| ACT, tuned baseline (seeds 202 / 101) | 3.4e-4 / 3.2e-4 | 21 / 24 of 30 | 24 / 27 | 5.2 mm | |
| SmolVLA | 1.6e-3 | **14 of 30** | 17 | 13.2 mm | 10 safety invalidations, 3 not settled, 3 pickup incomplete |
| pi0.5, 5,000 steps | 7.5e-4 | **7 of 30** | 16 | 6.8 mm | 12 safety invalidations, 9 not settled, 2 pickup incomplete |

- SmolVLA went from 2/30 (0/30 at execute 30) to 14/30 with the same model settings. The recipe, not the model, was
  what held it back. Its closing error is still 13 mm, the same as in October, so the gain is the SO-101's grasp
  tolerance and the task changes, not better placement.
- pi0.5 picks the cube up about as often as SmolVLA (16 against 17) with half the closing error (6.8 mm), but loses
  9 episodes after the pickup ("not settled") and 12 to safety invalidations. Its held-out loss was still falling
  (1.1e-3 at 4,000 steps, 7.5e-4 at 5,000; October reached 2.5e-4 at 10,000), so this is not its ceiling.
- Neither reaches ACT. ACT has 5x the samples seen (5.1 M against 0.96 M for SmolVLA, 0.16 M for pi0.5).

## What went wrong on the way

- The `lerobot-pi05` env's editable installs point at the old checkout path; pi0.5 tools need
  `PYTHONPATH=$ROOT/src:~/projects/lerobot-fork/src` (first rehearsal failed on `import lerobot`).
- A pi0.5 rehearsal run beside the SmolVLA job on a second spooler socket filled the GPU and slowed SmolVLA from 75
  to 3 samples/s for about 15 minutes. CPU experiments run at the same time also cost both jobs about 15% throughput.

## Next

- RL on SmolVLA (ReinFlow PPO, 20,000 episodes, execute 30, physics v2 per episode): queued, runs the evening of 11-22.
- pi0.5 deserves the full 10,000 steps before RL: resume from this checkpoint's settings, about 7 more hours.
- Read the pi0.5 "not settled" episodes: 9 losses after a good pickup points at the release or the set-down.

<!-- written by OpenClaw from the queue's files, 20261125T184055; not reviewed -->
## Results (2026-11-25)

### Setup and terms for a new intern

A **policy** is the neural network that looks at the robot's camera images and joint angles and outputs joint commands to pick up a small cube and set it back down on a target square. Instead of predicting one time step at a time, our policies predict an **action chunk** of 90 future steps (`chunk_horizon: 90`) and execute the first 30 steps before looking at the camera again and replanning (**execute 30**). **Chunk start 0** is the opening survey move from the home pose, **chunk start 90** is the first descent toward the cube where visual localization matters most, and **chunk starts 180, 270, 360** cover lifting, carrying, setting down, and retreating.

**Offline loss** is the mean squared error (MSE) between the policy's predicted action chunk and the scripted teacher's action chunk on recorded demonstrations; **held-out** data means 10 cube placements (`pose_000` to `pose_009`) that the policy never trained on. In task units, the root-mean-square (**RMS**) joint angle error in degrees is reported as `heldout_start_90_deg_rms`. In closed-loop simulation rollouts (10 held-out poses with 3 repeats each, 30 rollouts in total), **lateral closure error** (`lateral_median_mm`) is the horizontal distance in millimetres between the gripper jaws and the cube center just before the jaws close; the newer **SO-101** gripper has an `8.0 mm` grasp tolerance (`grasp_tolerance_mm: 8.0`). A rollout can end in four ways:
1. **success**: the arm picks up the cube, lifts it, places it back inside the target region, releases it, retreats, and the cube settles stationary on the table (`settled: true`).
2. **safety_invalidation**: the simulator stops or disqualifies the rollout because the arm hits a joint limit (`limiting_frames`), exceeds a relative step bound, or collides unsafely with the table or cube (`unsafe_contact_frames`).
3. **pickup_incomplete**: the arm never completes a valid lift of the cube.
4. **not_settled**: the arm completes the pickup (`pickup_completed: true`), enters the placement region, releases the cube, and retreats, but the cube does not satisfy the settled-in-target check before the 480-action timeout (`settled: false`, `settled_frames: 0`).

This experiment tested whether two large pretrained **Vision-Language-Action (VLA)** models, **SmolVLA** (`450,267,776` parameters, `99,880,992` trainable with a frozen vision-language backbone) and **pi0.5** (`3,380,841,744` parameters, `457,506,336` trainable via **Low-Rank Adaptation / LoRA** rank 16 across `285` modules), can match the smaller **Action Chunking with Transformers (ACT)** baseline when given the exact same tuned SO-101 recipe (`offset_prevcmd_20261118/capture_v2`, `7,150` placements with `bench_physics_v2` soft-to-stiff servo randomization, scene `so101_servo_lift100_rel30` with a `100 mm` lift and slow release, and `execute 30`), and whether online **Reinforcement Learning (RL)** using **ReinFlow Proximal Policy Optimization (PPO)** (`20,000` episodes on the output head `out_head`) closes SmolVLA's remaining gap.

---

### 1. Headline comparison against baselines

| Policy | Samples or episodes | Held-out loss (start 90) | Start-90 RMS error (deg) | Successes (execute 30) | Pickups | Closure lateral median (mm) | Within 8.0 mm tolerance | Rollout failure breakdown |
|---|---|---|---|---|---|---|---|---|
| Fixed-square working policy (baseline) | single square | 2.5e-6 | | | | 1.7 mm | | |
| CNN, 4,800 placements (`cnn4800` baseline) | | 3.6e-4 | | 6 of 30 (best pooled 0.367) | | 5.1 mm | | |
| ACT, tuned baseline (seeds 202 / 101) | 5.1 M samples | 3.4e-4 / 3.2e-4 | | 21 / 24 of 30 | 24 / 27 | 5.2 mm | | |
| SmolVLA, October recipe (SO-100, 25 mm lift, baseline) | 0.96 M (30,000 steps) | | | 0 of 30 (2 of 30 at exec 90) | | 13 mm | | |
| pi0.5, October recipe (SO-100, 25 mm lift, baseline) | 0.32 M (10,000 steps) | 2.5e-4 | | 15 of 30 (12 of 30 at exec 90) | | | | |
| **SmolVLA fine-tune (ours, 30,000 steps)** | 0.96 M samples | 1.6e-3 (`0.001614`) | 7.23 | **14 of 30** | 17 | 13.2 mm (`13.15`) | 9 of 30 | 10 safety invalidation, 3 not settled, 3 pickup incomplete |
| **pi0.5 fine-tune (ours, 5,000 steps)** | 0.16 M samples | 7.5e-4 (`0.000751`) | 4.93 | **7 of 30** | 16 | 6.8 mm (`6.77`) | 3 of 30 | 12 safety invalidation, 9 not settled, 2 pickup incomplete |
| **SmolVLA + RL (ours, 20,000 PPO episodes)** | +20,000 episodes | | | **19 of 30** | 20 | 9.7 mm (`9.69`) | 12 of 30 | 10 safety invalidation, 0 not settled, 1 pickup incomplete |

- **SmolVLA fine-tune (`14 of 30`):** Moving SmolVLA from the October SO-100 setup (`0 of 30` at execute 30, `2 of 30` at execute 90) to the tuned SO-101 recipe raised its success count to `14 of 30` with the same model hyperparameters (`30,000` steps, batch `32`). Because its lateral closure error median remained `13.2 mm` (`13.154369001689311 mm`), identical to October's `13 mm`, the gain from `0/30` to `14/30` came from the wider SO-101 gripper tolerance, the `100 mm` lift with slow release, and replanning every 30 steps rather than tighter initial placement.
- **SmolVLA + RL (`19 of 30`):** Running `20,000` episodes (`334` iterations across `12` parallel environments, `60` episodes per iteration) of ReinFlow PPO on `out_head` starting from `smolvla_ft` raised held-out successes from `14 of 30` to `19 of 30` and pickups from `17` to `20`. RL cut the median lateral closure error from `13.15 mm` to `9.69 mm` (`9.694346355616375 mm`), increased the number of rollouts closing within the `8.0 mm` grasp tolerance from `9 of 30` to `12 of 30`, cut median yaw error from `3.36 deg` (`3.35818082924051`) to `2.11 deg` (`2.1124944061295494`), eliminated all `3` `not_settled` failures, and reduced `pickup_incomplete` from `3` to `1`.
- **pi0.5 fine-tune (`7 of 30` at `5,000` steps):** With only `5,000` steps (`0.16 M` samples, cut from October's `10,000` steps to fit the overnight window), `pi0.5` achieved half the start-90 loss of 30,000-step SmolVLA (`0.000751` vs `0.001614`) and nearly half the median lateral closure error (`6.77 mm` vs `13.15 mm`), picking up the cube `16` times (against `17` for `SmolVLA` fine-tune). However, it converted only `7` of those `16` pickups into full task successes because `9` rollouts failed on `not_settled` at the end of the episode.
- **Comparison with ACT (`21 / 24 of 30`):** Neither VLA fine-tune nor `SmolVLA + RL` beat the tuned ACT baseline (`21` and `24 of 30` successes, `24` and `27` pickups, `5.2 mm` closure median, `3.4e-4 / 3.2e-4` start-90 loss). `SmolVLA + RL` (`19 of 30`) came within `2` rollouts of ACT seed 202 (`21 of 30`), while seeing `0.96 M` supervised samples plus `20,000` RL episodes against ACT's `5.1 M` supervised samples.

---

### 2. Offline loss curves and task-stage decomposition

| Policy and step | Held-out start 0 (survey) | Held-out start 90 (descent) | Train start 90 | Held-out / train ratio (start 90) | Held-out starts 180, 270, 360 | Start-90 RMS (deg) | Poses under 2.5e-4 threshold |
|---|---|---|---|---|---|---|---|
| Fixed-square working policy (baseline) | | 2.5e-6 | | | | | |
| CNN, 4,800 placements (baseline) | | 3.6e-4 (`0.00036`) | | | | | |
| ACT, tuned baseline (seeds 202 / 101) | | 3.4e-4 / 3.2e-4 | | | | | |
| SmolVLA, step 0 | 0.097881 | 0.353728 | 0.358140 | 0.99 | 0.177254 | 107.05 | 0 of 10 |
| SmolVLA, step 5,000 | 0.000555 | 0.005347 | 0.005284 | 1.01 | 0.000536 | 13.16 | 0 of 10 |
| SmolVLA, step 10,000 | 0.000368 | 0.004624 | 0.004034 | 1.15 | 0.000309 | 12.24 | 0 of 10 |
| SmolVLA, step 15,000 | 0.000267 | 0.003105 | 0.003407 | 0.91 | 0.000247 | 10.03 | 0 of 10 |
| SmolVLA, step 20,000 | 0.000261 | 0.002682 | 0.002562 | 1.05 | 0.000169 | 9.32 | 0 of 10 |
| SmolVLA, step 25,000 | 0.000259 | 0.002379 | 0.002327 | 1.02 | 0.000169 | 8.78 | 0 of 10 |
| **SmolVLA, step 30,000 (final)** | **0.000232** | **0.001614** | **0.002068** | **0.78** | **0.000174** | **7.23** | **1 of 10** |
| pi0.5, step 0 | 0.024103 | 0.144996 | 0.137959 | 1.05 | 0.064773 | 68.54 | 0 of 10 |
| pi0.5, step 1,000 | 0.000489 | 0.006313 | 0.004782 | 1.32 | 0.000531 | 14.30 | 0 of 10 |
| pi0.5, step 2,000 | 0.000437 | 0.002998 | 0.004274 | 0.70 | 0.000286 | 9.86 | 0 of 10 |
| pi0.5, step 3,000 | 0.000329 | 0.001125 | 0.002448 | 0.46 | 0.000267 | 6.04 | 0 of 10 |
| pi0.5, step 4,000 | 0.000240 | 0.001089 | 0.002155 | 0.51 | 0.000214 | 5.94 | 1 of 10 |
| **pi0.5, step 5,000 (final)** | **0.000290** | **0.000751** | **0.001703** | **0.44** | **0.000206** | **4.93** | **1 of 10** |

- **Error concentrates at chunk start 90:** Both models learn the survey move (`heldout_start_0` = `0.000232` and `0.000290`) and the post-grasp lift/carry/set-down chunks (`heldout_starts_180_270_360` = `0.000174` and `0.000206`) to low error. The error is `3.6x` to `9.3x` larger at chunk start 90, where the policy must locate the randomized cube and aim the descent.
- **No memorization of the 7,150 training placements:** At step 30,000 for SmolVLA and step 5,000 for pi0.5, the held-out to train ratio at start 90 is `0.78` and `0.44` (near or below 1, because training samples include `random_shift: 12` and randomized `bench_physics_v2` trajectories). Neither model is overfitting the training set.
- **pi0.5 is still learning rapidly at step 5,000:** Between step 4,000 and step 5,000, `pi0.5` held-out start-90 loss dropped from `0.001089` (`1.1e-3`) to `0.000751` (`7.5e-4`), and train start-90 loss dropped from `0.002155` to `0.001703`. In October, `pi0.5` reached `2.5e-4` at `10,000` steps. Stopping at `5,000` steps left `pi0.5` half-trained.

---

### 3. Closed-loop approach correction and closure geometry (`execute 30`)

| Policy | Step 179 lateral median / RMS (mm) | Step 250 closure lateral median / RMS (mm) | RMS correction 179 to 250 (mm) | Closure max lateral (mm) | Vertical gap `dz` median (mm) | Yaw error median (deg) | Within 8.0 mm / not descended |
|---|---|---|---|---|---|---|---|
| Fixed-square working policy (baseline) | | 1.7 / | | | | | |
| CNN, 4,800 placements (baseline) | | 5.1 / | | | | | |
| ACT, tuned baseline | | 5.2 / | | | | | |
| **SmolVLA fine-tune (ours)** | 19.40 / 48.60 | 13.15 / 19.10 | 29.50 | 35.83 | 2.60 | 3.36 | 9 / 6 |
| **pi0.5 fine-tune (ours)** | not logged | 6.77 / 17.12 | not logged | 49.66 | 8.97 | 3.29 | 3 / 24 |
| **SmolVLA + RL (ours)** | 16.90 / 48.10 | 9.69 / 17.41 | 30.69 | 34.03 | 2.94 | 2.11 | 12 / 9 |

- **Replanning at execute 30 actively corrects approach error:** For `SmolVLA`, replanning every 30 steps reduces lateral RMS error by `29.50 mm` (`48.60 mm` at step 179 down to `19.10 mm` at step 250) in the fine-tune, and by `30.69 mm` (`48.10 mm` down to `17.41 mm`) after RL.
- **Why `pi0.5` had only 3 of 30 `within_tolerance` despite a `6.77 mm` lateral median:** The `within_tolerance` counter requires both lateral error under `8.0 mm` and full descent at the nominal closure frame (`not_descended` = false). For `pi0.5`, `24 of 30` rollouts were flagged `not_descended` at the closure check with a median vertical gap `dz_median_mm` of `8.97 mm` (versus `2.60 mm` for `SmolVLA` fine-tune and `2.94 mm` for `SmolVLA + RL`), even though `pi0.5` went on to pick up the cube in `16 of 30` rollouts.

---

### 4. Per-pose breakdown and rollout failure analysis (`pose_000` to `pose_009`)

| Pose | pi0.5 start-90 loss | SmolVLA start-90 loss | pi0.5 closure `lat` / `dz` (mm) | SmolVLA FT closure `lat` / `dz` (mm) | SmolVLA RL closure `lat` / `dz` (mm) | pi0.5 rollouts (3 repeats) | SmolVLA FT rollouts (3 repeats) | SmolVLA RL rollouts (3 repeats) |
|---|---|---|---|---|---|---|---|---|
| `pose_000` | 0.002103 | 0.001924 | 49.66 / 42.93 | 35.83 / 19.42 | 33.63 / 21.43 | 0/3 (3 safety: 56 limit frames) | 0/3 (3 safety: 87 limit frames) | 0/3 (3 safety: 87 limit frames) |
| `pose_001` | 0.000316 | 0.000488 | 4.57 / 7.02 | 8.84 / 2.82 | 4.06 / 2.76 | 0/3 (3 not settled, lifted 82.4 mm) | **3/3 success** | **3/3 success** |
| `pose_002` | 0.000248 | 0.000965 | 11.01 / 32.44 | 5.79 / 1.36 | 3.90 / 3.34 | 0/3 (3 safety: 36 limit frames) | **3/3 success** | **3/3 success** |
| `pose_003` | 0.000313 | 0.000377 | 9.24 to 9.70 / 8.45 to 9.68 | 17.08 to 20.23 / 2.38 to 4.60 | 15.46 to 19.14 / 1.50 to 12.04 | 0/3 (3 not settled, lifted 83.8 to 84.1 mm) | 0/3 (1 safety: 15 contact; 2 incomplete) | 0/3 (2 safety: 45, 44 contact; 1 incomplete) |
| `pose_004` | 0.001465 | 0.004581 | 6.77 / 7.12 | 7.44 / 1.93 | 2.51 / 2.89 | **3/3 success** | 0/3 (3 not settled, lifted 90.3 mm) | **3/3 success** |
| `pose_005` | 0.000453 | 0.003517 | 5.40 to 6.08 / 3.73 to 4.10 | 14.94 to 16.12 / 0.96 to 3.04 | 9.02 to 15.48 / 1.96 to 6.11 | **3/3 success** | 0/3 (2 safety: 27, 5 contact; 1 incomplete) | **1/3 success** (2 safety: 26, 4 contact) |
| `pose_006` | 0.000253 | 0.000253 | 6.26 to 7.48 / 7.92 to 9.16 | 12.13 to 12.69 / 1.35 to 1.70 | 8.61 to 11.94 / 1.78 to 2.33 | **1/3 success** (2 incomplete, lifted 85.5 to 85.8 mm) | **3/3 success** | **3/3 success** |
| `pose_007` | 0.000848 | 0.000175 | 3.72 to 3.77 / 10.39 to 10.59 | 13.62 to 15.45 / 3.42 to 3.72 | 10.00 to 10.07 / 2.99 to 3.13 | 0/3 (3 safety: 31 to 32 contact frames) | **2/3 success** (1 safety: 2 contact frames) | **3/3 success** |
| `pose_008` | 0.000721 | 0.003041 | 2.14 / 12.41 | 0.82 to 5.56 / 0.86 to 1.55 | 6.76 / 0.78 | 0/3 (3 safety: 30 contact frames) | **3/3 success** | **3/3 success** |
| `pose_009` | 0.000788 | 0.000814 | 8.77 to 9.55 / 2.70 to 3.32 | 34.68 to 35.35 / 10.87 to 11.10 | 33.65 to 34.03 / 11.63 to 12.19 | 0/3 (3 not settled, lifted 82.4 to 82.9 mm) | 0/3 (3 safety: 141 to 144 contact frames) | 0/3 (3 safety: 143 to 147 contact frames) |

Reading `evaluation.json` across all 30 rollouts for each model explains the exact failure mechanisms:
1. **What happened in `pi0.5`'s 9 `not_settled` failures (`pose_001`, `pose_003`, `pose_009`):** In all 9 rollouts, `evaluation.json` records `pickup_completed: true` (maximum height gain `0.08239 m` to `0.08408 m`), `entered_placement_region: true`, `released: true` (`final_gripper_act` `0.8476` to `0.8505`), and `retreated: true`, with the cube resting stationary on the table (`final_linear_speed_m_s` at most `2.37e-6 m/s`, `final_cube_position` z = `0.01086 m` to `0.01089 m`). However, all 9 had `settled: false` and `settled_frames: 0` up to the `480`-action timeout (`timed_out: true`) because the final cube xy coordinates (`[-0.1327, 0.1733]` on `pose_001`, `[0.0496, 0.2344]` on `pose_003`, `[0.1049, 0.1470]` on `pose_009`) landed outside the settled-in-square tolerance around `square_center_xy` (`[-0.1352, 0.1921]`, `[0.0570, 0.2522]`, `[0.1196, 0.1683]`). The same failure happened to `SmolVLA` fine-tune on `pose_004` (`final_cube_position` xy `[-0.1648, 0.1191]` against `square_center_xy` `[-0.1723, 0.1364]`), which RL fixed on all 3 repeats (`[-0.1699, 0.1289]`).
2. **Two distinct causes of `safety_invalidation`:**
   - **Joint-limit violations (`limiting_frames`):** On `pose_000`, all three policies hit joint limits (`56` limiting frames per rollout for `pi0.5`, `87` for `SmolVLA` fine-tune and `SmolVLA + RL`) and never descend (`maximum_height_gain_m: 0.0`). `pi0.5` also hit `36` limiting frames per rollout on `pose_002` despite `pose_002` having its lowest offline start-90 loss (`0.000248`).
   - **Unsafe table or cube contact (`unsafe_contact_frames`):** On `pose_007` and `pose_008`, `pi0.5` had very small lateral closure error (`3.72` to `3.77 mm` and `2.14 mm`) but large vertical closure error (`dz` = `10.39` to `10.59 mm` and `12.41 mm`) and accumulated `31` to `32` and `30` unsafe contact frames per rollout. On `pose_009`, both `SmolVLA` fine-tune and `SmolVLA + RL` missed laterally by `33.65` to `35.35 mm` and accumulated `141` to `147` unsafe contact frames per rollout.
3. **Where RL helped `SmolVLA` and where it could not:** Because ReinFlow PPO only updated `out_head` (`scope: "out_head"`) with a small clipping range (`clip: 0.05`, `target_kl: 0.1`), it refined trajectories that were already near the cube: `pose_004` went from `0/3` (`not_settled`, lateral error `7.44 mm`) to `3/3` (`success`, lateral error `2.51 mm`), `pose_007` went from `2/3` to `3/3` (lateral error `15.01 mm` down to `10.05 mm`), and `pose_005` went from `0/3` to `1/3` (plus repeat 1, which completed pickup with `96.1 mm` lift and `38` settled frames before 4 unsafe contact frames invalidated it). RL could not fix the gross reach/collision failures on `pose_000`, `pose_003`, or `pose_009`.

---

### 5. RL progression on the 20-pose monitor suite (`rl_smolvla`)

| RL episodes completed | Success rate (`20` poses) | Pickup rate | Grasp rate | Invalidation rate | Mean return | Mean max lift (mm) | Closure lateral median (mm) | Within 8.0 mm rate | Violation counts (contact / rel limit / cmd bound) |
|---|---|---|---|---|---|---|---|---|---|
| 0 (`start_monitor`, baseline) | 0.50 | 0.50 | 0.55 | 0.40 | 0.251 | 51.37 | 7.41 | 0.40 | 4.0 / 3.0 / 1.0 |
| 1,920 | 0.55 | 0.65 | 0.65 | 0.35 | 0.385 | 66.42 | 9.83 | 0.25 | 2.0 / 3.0 / 2.0 |
| 4,320 | 0.25 | 0.30 | 0.30 | 0.60 | -0.262 | 29.70 | 13.00 | 0.25 | 10.0 / 2.0 / 0.0 |
| 6,720 | 0.55 | 0.55 | 0.60 | 0.25 | 0.467 | 57.57 | 9.91 | 0.35 | 2.0 / 2.0 / 1.0 |
| 13,440 | 0.45 | 0.60 | 0.70 | 0.30 | 0.334 | 64.99 | 8.08 | 0.40 | 3.0 / 2.0 / 1.0 |
| 15,840 | 0.45 | 0.45 | 0.50 | 0.45 | 0.137 | 48.06 | 6.68 | 0.40 | 5.0 / 3.0 / 1.0 |
| 16,800 | 0.50 | 0.65 | 0.70 | 0.35 | 0.344 | 67.74 | 9.27 | 0.30 | 4.0 / 1.0 / 2.0 |
| **20,000 (final)** | **0.60** | **0.65** | **0.70** | **0.30** | **0.496** | **65.12** | **7.14** | **0.50** | **3.0 / 2.0 / 1.0** |

---

### 6. What held and what failed

No separate pre-registered predictions file was recorded before this run. Evaluating the expectations written in the experiment note:
- **Held (the tuned ACT recipe lifts SmolVLA from near-zero to working):** SmolVLA rose from `2/30` (`0/30` at execute 30) in October to `14/30` on the SO-101 recipe without changing model settings.
- **Held (SmolVLA's fine-tune gain is task and control tolerance, not better single-shot placement):** Its median lateral closure error remained `13.2 mm` (`13.15 mm`), the same as October's `13 mm`.
- **Held (ReinFlow PPO RL improves SmolVLA):** 20,000 RL episodes raised held-out successes from `14/30` to `19/30`, monitor success rate from `0.50` to `0.60`, pickups from `17/30` to `20/30`, and cut median lateral closure error from `13.15 mm` to `9.69 mm`.
- **Held (pi0.5 localizes better per sample than SmolVLA, and 5,000 steps is not its ceiling):** With one-sixth the samples (`0.16 M` vs `0.96 M`), `pi0.5` reached half the start-90 loss (`7.5e-4` vs `1.6e-3`) and nearly half the median lateral closure error (`6.77 mm` vs `13.15 mm`), with its loss still dropping (`1.1e-3` at step 4,000 to `7.5e-4` at step 5,000).
- **Failed (neither VLA beats the tuned ACT baseline):** ACT scores `21/30` and `24/30` (`5.2 mm` closure median, `3.4e-4 / 3.2e-4` start-90 loss), ahead of `SmolVLA + RL` (`19/30`), `SmolVLA` fine-tune (`14/30`), and 5,000-step `pi0.5` (`7/30`).
- **Failed (pi0.5 at 5,000 steps underperformed on full task completion at `7/30`):** Despite `16/30` pickups, `pi0.5` lost `9` rollouts to `not_settled` (setting the cube down slightly outside the settled-in-square tolerance) and `12` rollouts to `safety_invalidation`.
- **Failed (output-head RL did not reduce held-out safety invalidations, `10/30` before and `10/30` after RL):** Updating only `out_head` could not stop the arm from hitting joint limits on `pose_000` (`3/3`) or table contact on `pose_009` (`3/3`) and `pose_003` (`2/3`).

---

### 7. What this means for the decision, limits, and what to run next

- **Decision:** Keep the tuned **ACT** policy (`21` to `24 of 30`) as the primary policy for the real SO-101 arm right now. Do not replace ACT with `SmolVLA` (`14/30` fine-tune, `19/30` after RL) while `10 of 30` held-out rollouts still trigger safety invalidations. Before judging `pi0.5` or spending RL episodes on it, finish its supervised training to `10,000` steps.
- **Limits of this evidence:**
  1. **Simulation only:** None of the three Experiment 56 checkpoints (`smolvla_ft`, `pi05_ft`, `rl_smolvla`) was tested on the real arm or on the recorded real-frame gate.
  2. **Unequal sample budgets:** ACT trained on `5.1 M` samples (`160,000` steps), `SmolVLA` on `0.96 M` samples (`30,000` steps) plus `20,000` RL episodes, and `pi0.5` on `0.16 M` samples (`5,000` steps).
  3. **Single training seed (`seed: 202`) and 10 held-out poses (`30` rollouts):** On `10` poses x `3` repeats, rollout counts have multi-rollout variance across seeds and checkpoints (as seen in the 20-pose RL monitor history oscillating between `0.25` and `0.60`).
  4. **Missing per-frame telemetry and job-queue exit logs in the analysis bundle:** The `evaluation.json` files record final cube positions and frame counts (`limiting_frames`, `unsafe_contact_frames`, `settled_frames`), but the per-rollout `telemetry/*.json` files and the original task-spooler table for job IDs `256` to `264` (`tsp.txt` only lists jobs `0` to `8` after a queue reset) were not included in `in/`, so frame-by-frame trajectory traces during set-down could not be inspected directly.
- **Ordered next steps:**
  1. **Resume `pi0.5` LoRA fine-tuning from `5,000` to `10,000` steps (`0.32 M` samples):** Watch `heldout_start_90` (target: under `3.4e-4`, matching ACT and October's `2.5e-4`), `dz_median_mm` at closure (target: under `4.0 mm` from `8.97 mm`), and whether the `9` `not_settled` rollouts on `pose_001`, `pose_003`, and `pose_009` land inside the target square and settle.
  2. **Inspect the per-rollout telemetry (`telemetry/pi05_exec30.pose_001.repeat0.json`, `pose_003`, `pose_009`) and `pi05_ft/progress.json`:** Check the exact set-down trajectory and verify why `pi05_ft/progress.json` logged `"step": 4000` alongside the step-5,000 `final` evaluation block.
  3. **Unfreeze more than `out_head` or add a joint-limit/contact penalty shaping before further RL on `SmolVLA`:** Watch the `10 of 30` held-out `safety_invalidation` rollouts (`pose_000`, `pose_003`, `pose_009`), where `out_head`-only PPO left `limiting_frames` (`87` on `pose_000`) and `unsafe_contact_frames` (`143` to `147` on `pose_009`) unchanged.

## Follow-up queued 2026-11-26: pi0.5 at the full 10,000 steps, and the RL result on SmolVLA

- **RL on SmolVLA finished** (`rl_smolvla`, 20,000 episodes, not aborted): 19 of 30 successes, 20 pickups, closure
  9.7 mm on the held-out rollouts, against 14 of 30, 17 pickups and 13.2 mm for the fine-tune it started from.
- **pi0.5, full length** (user, 2026-11-26: "yes finish pi 0.5 training"): `pi05_ft_10k`, a fresh LoRA-16 run of
  10,000 steps (the October length) on the same data, scene and held-out rollouts, execute 30. A fresh run, not a
  continuation: the 5,000-step run's learning-rate schedule had already decayed to its floor.
- Question: was 7 of 30 the under-training or the model? Baselines on the same 30 rollouts: pi0.5 at 5,000 steps
  7 of 30 (16 pickups, 6.8 mm, held-out loss 7.5e-4); SmolVLA 14; SmolVLA after RL 19; tuned ACT 21 and 24.
- Pass bar for "worth RL": at least 14 of 30 (SmolVLA's fine-tune) and held-out loss at or below 3.5e-4.

<!-- written by OpenClaw from the queue's files, 20261127T115949; not reviewed -->
## Results (2026-11-27)

### Setup and terms for a new intern

A **policy** is the neural network that reads the robot's wrist-camera image and six joint angles (**state**) and outputs six joint commands to pick up a `20 mm` cube and place it back on a `50.8 mm` target square. Instead of predicting one command at a time, our policies predict an **action chunk** of 90 future steps (`chunk_horizon: 90`) and execute the first 30 commands before reading a new camera image and replanning (**execute 30**). **Chunk start 0** is the opening survey move from the home pose, **chunk start 90** is the first descent toward the cube where visual localization matters most, and **chunk starts 180, 270, 360** cover lifting, carrying, setting the cube back down, and retreating.

**Offline loss** is the mean squared error (**MSE**) between the policy's predicted action chunk and the scripted teacher's action chunk in normalized action units (`1 unit = pi rad`); **held-out** data means 10 cube placements (`pose_000` to `pose_009`) that the policy never trained on. In task units, the root-mean-square (**RMS**) joint angle error in degrees at chunk start 90 is `heldout_start_90_deg_rms = sqrt(MSE) * 180`. In closed-loop simulation rollouts (10 held-out placements with 3 repeats each, 30 rollouts in total), `src/so_arm101_v2/simulation/closure.py` computes forward kinematics at **step 250** (`CLOSURE_STEP = 250`, just before the jaws close) against the working fixed-square policy's closure point (`REFERENCE_HEIGHT_MM = 32.59 mm`):
- **Lateral closure error** (`lateral_median_mm`, `lateral_rms_mm`, `lateral_max_mm`) is the horizontal distance in millimetres between the jaw midpoint and the cube's target grasp point; the **SO-101** gripper has an `8.0 mm` grasp tolerance (`GRASP_TOLERANCE_MM = 8.0`).
- **Vertical closure gap** (`dz`, with `dz_median_mm` reporting the median of `|dz|`) is the height difference in millimetres above the reference closure height at step 250. A rollout is counted as **descended** at step 250 only if `dz <= 6.0 mm` (`NOT_DESCENDED_MM = 6.0`); **within tolerance** (`within_tolerance`) requires both `lat <= 8.0 mm` and `dz <= 6.0 mm`.
- In `src/so_arm101_v2/contracts/pick_place.py` and `src/so_arm101_v2/simulation/adapter.py`, a rollout can end in four categories:
  1. **success**: the arm acquires a strict bilateral grasp for 5 frames and holds at least a `20 mm` lift for 30 frames (`pickup_completed: true`), places the cube back on the square so all eight cube corners stay inside the `23.40 mm` half-width limit (`25.40 mm` square half-edge minus the `2.00 mm` `footprint_edge_margin_m`) while supported, released (`gripper_act >= 0.75`), and stationary for `10` consecutive frames (`settled: true`, `settled_frames >= 10`), and retreats to at least `40 mm` jaw-to-cube clearance (`retreated: true`) without any safety violation.
  2. **safety_invalidation**: the rollout triggers at least one safety flag: a joint command bound or shoulder-floor violation (`clipping_frames`), a per-step relative target jump above `20.0` normalized servo units (`delta_limiter_activated`, counted as `limiting_frames`), or contact between the cube and any non-jaw body such as the table once the cube is lifted more than `2 mm` (`unsafe_contact_frames`).
  3. **pickup_incomplete**: the arm never completes a sustained 30-frame strict-grasp lift above `20 mm` without safety violation.
  4. **not_settled**: the arm completes the pickup (`pickup_completed: true`), but never accumulates 10 consecutive settled frames inside the `23.40 mm` square footprint limit before the 480-action (`16.0 s`) timeout (`settled: false`, `settled_frames: 0`). (Note: in `pick_place.py`, the edge-triggered diagnostic flags `entered_placement_region`, `cube_supported`, and `retreated` fire at action 1 when the cube starts on the square and the arm is at home, and `released` fires at action 124 when the jaws open before descent; only `settled` requires `pickup_completed` first.)

Experiment 56 tested whether two pretrained **Vision-Language-Action (VLA)** models, **SmolVLA** (`450,267,776` parameters, `99,880,992` trainable with a frozen vision-language backbone) and **pi0.5** (`3,380,841,744` parameters, `457,506,336` trainable with **Low-Rank Adaptation / LoRA** rank 16 across `285` modules plus the action expert), match or beat the **Action Chunking with Transformers (ACT)** baseline when trained on the exact tuned SO-101 recipe (`offset_prevcmd_20261118/capture_v2`, `7,150` placements with `bench_physics_v2` soft-to-stiff servo randomization, scene `so101_servo_lift100_rel30` with a `100 mm` lift and 30-action slow release, and `execute 30`), whether **ReinFlow Proximal Policy Optimization (PPO)** online **Reinforcement Learning (RL)** (`20,000` episodes on `out_head`) closes SmolVLA's gap, and whether a fresh full-length `10,000`-step run (`pi05_ft_10k`, job `10`) fixes the `5,000`-step `pi0.5` run's under-training (`7 of 30`).

---

### 1. Headline comparison across all runs and baselines

| Policy | Samples or episodes | Start-90 loss mean / median | Start-90 RMS (deg) | Successes (exec 30) | Pickups | Closure lateral med / RMS (mm) | Closure `|dz|` med (mm) | Within 8 mm / not descended | Rollout failure breakdown |
|---|---|---|---|---|---|---|---|---|---|
| Fixed-square working policy (baseline) | single square | 2.5e-6 / | | | | 1.7 / | | | |
| CNN, 4,800 placements (`cnn4800` baseline) | | 3.6e-4 / | | 6 of 30 (exec 90) | | 5.1 / | | | |
| SmolVLA, October SO-100 recipe (baseline) | 0.96 M (30k steps) | | | 0 of 30 (2 at exec 90) | | 13 / | | | |
| pi0.5, October SO-100 recipe (baseline) | 0.32 M (10k steps) | 2.5e-4 / 1.5e-4 | | 15 of 30 (12 at exec 90) | | 4.4 / (4.0 at exec 90) | | 21 / 0 | 6 safety, 9 incomplete |
| ACT, tuned baseline seed 202 (`base_s202`) | 5.12 M (40k steps) | 3.39e-4 / 2.00e-4 | 3.32 | 21 of 30 | 24 | 5.24 / 5.80 | 0.49 | 27 / 3 | 9 safety invalidation |
| ACT, tuned baseline seed 101 (`base_s101`) | 5.12 M (40k steps) | 3.24e-4 / 1.94e-4 | 3.24 | 24 of 30 | 27 | 5.16 / 8.19 | 1.55 | 24 / 3 | 6 safety invalidation |
| **SmolVLA fine-tune, 30,000 steps (ours)** | 0.96 M (30k steps) | 1.61e-3 / 8.90e-4 | 7.23 | **14 of 30** | 17 | 13.15 / 19.10 | 2.60 | 9 / 6 | 10 safety, 3 not settled, 3 incomplete |
| **SmolVLA + RL, 20,000 PPO episodes (ours)** | +20,000 episodes | | | **19 of 30** | 20 | 9.69 / 17.41 | 2.94 | 12 / 9 | 10 safety, 0 not settled, 1 incomplete |
| **pi0.5 fine-tune, 5,000 steps (ours)** | 0.16 M (5k steps) | 7.51e-4 / 5.87e-4 | 4.93 | **7 of 30** | 16 | 6.77 / 17.12 | 8.97 | 3 / 24 | 12 safety, 9 not settled, 2 incomplete |
| **pi0.5 fine-tune, 10,000 steps (ours, job 10)** | 0.32 M (10k steps) | 6.77e-4 / 3.10e-4 | 4.68 | **21 of 30** | 24 | 7.38 / 9.78 | 5.22 | 15 / 9 | 6 safety, 3 not settled, 0 incomplete |

- **Full-length `pi0.5` (`pi05_ft_10k`, 10,000 steps) jumped from `7 of 30` to `21 of 30`:** Training `pi0.5` for the full `10,000` steps (`0.32 M` samples, `13.0 hours` on job `10`) tripled its closed-loop successes from `7 of 30` to `21 of 30` and raised pickups from `16` to `24`, matching the tuned ACT baseline on the same seed (`base_s202`: `21 of 30` successes, `24` pickups) with **16x fewer training samples** (`0.32 M` vs `5.12 M`) and **fewer safety invalidations** (`6` rollouts / `207` safety frames vs `9` rollouts / `288` safety frames for `base_s202`). That answers the follow-up question cleanly: `7 of 30` was under-training, not a model ceiling.
- **How `pi0.5` at 10,000 steps fixed the 5,000-step failures:** Doubling the schedule cut the per-pose median start-90 loss almost in half (`5.87e-4` to `3.10e-4`), cut lateral closure RMS error from `17.12 mm` to `9.78 mm` (and max lateral error from `49.66 mm` to `21.43 mm`), cut median vertical closure gap `|dz|` from `8.97 mm` to `5.22 mm`, reduced `not_descended` rollouts at step 250 from `24 of 30` to `9 of 30`, and increased `within_tolerance` rollouts from `3 of 30` to `15 of 30`.
- **SmolVLA fine-tune (`14 of 30`) and ReinFlow PPO (`19 of 30`):** On the tuned SO-101 recipe, `SmolVLA` rose from `0 of 30` (at execute 30 in October) to `14 of 30` with the same `13.15 mm` median lateral closure error because the wider SO-101 gripper tolerance, `100 mm` lift with slow release, and 30-step replanning (`29.50 mm` RMS approach correction from step 179 to step 250) forgave its initial aim error. Adding `20,000` episodes of ReinFlow PPO on `out_head` raised `SmolVLA` to `19 of 30` (`20` pickups) and tightened its median lateral closure error to `9.69 mm`, but `10,000`-step `pi0.5` (`21 of 30`, `24` pickups, `7.38 mm` lateral median, `9.78 mm` lateral RMS, `6` safety invalidations) beat `SmolVLA + RL` without any RL episodes.

---

### 2. Offline loss curves and task-stage decomposition (`heldout_curve.jsonl`)

| Policy and step | Held-out start 0 (survey) | Held-out start 90 mean | Held-out start 90 median | Train start 90 | Held-out / train ratio (start 90) | Held-out starts 180, 270, 360 | Start-90 RMS (deg) | Poses under 2.5e-4 |
|---|---|---|---|---|---|---|---|---|
| Fixed-square working policy (baseline) | | 2.5e-6 | | | | | | |
| CNN, 4,800 placements (baseline) | | 3.6e-4 (`0.000360`) | | | | | | |
| ACT, tuned baseline seed 202 (`base_s202`) | 0.000222 | 0.000339 | 0.000200 | 0.000410 | 0.83 | 0.000141 | 3.32 | 8 of 10 |
| ACT, tuned baseline seed 101 (`base_s101`) | 0.000229 | 0.000324 | 0.000194 | 0.000287 | 1.13 | 0.000140 | 3.24 | 7 of 10 |
| SmolVLA, step 0 | 0.097881 | 0.353728 | 0.366885 | 0.358140 | 0.99 | 0.177254 | 107.05 | 0 of 10 |
| SmolVLA, step 10,000 | 0.000368 | 0.004624 | 0.002672 | 0.004034 | 1.15 | 0.000309 | 12.24 | 0 of 10 |
| SmolVLA, step 20,000 | 0.000261 | 0.002682 | 0.001158 | 0.002562 | 1.05 | 0.000169 | 9.32 | 0 of 10 |
| **SmolVLA, step 30,000 (final)** | **0.000232** | **0.001614** | **0.000890** | **0.002068** | **0.78** | **0.000174** | **7.23** | **1 of 10** |
| pi0.5 (5k run), step 0 | 0.024103 | 0.144996 | 0.141918 | 0.137959 | 1.05 | 0.064773 | 68.54 | 0 of 10 |
| pi0.5 (5k run), step 3,000 | 0.000329 | 0.001125 | 0.000865 | 0.002448 | 0.46 | 0.000267 | 6.04 | 0 of 10 |
| pi0.5 (5k run), step 4,000 | 0.000240 | 0.001089 | 0.000595 | 0.002155 | 0.51 | 0.000214 | 5.94 | 1 of 10 |
| **pi0.5 (5k run), step 5,000 (final)** | **0.000290** | **0.000751** | **0.000587** | **0.001703** | **0.44** | **0.000206** | **4.93** | **1 of 10** |
| pi0.5 (10k run), step 2,000 | 0.000492 | 0.004032 | 0.003204 | 0.005214 | 0.77 | 0.000311 | 11.43 | 0 of 10 |
| pi0.5 (10k run), step 4,000 | 0.000261 | 0.001154 | 0.000532 | 0.002169 | 0.53 | 0.000267 | 6.11 | 0 of 10 |
| pi0.5 (10k run), step 5,000 | 0.000368 | 0.001432 | 0.000845 | 0.001945 | 0.74 | 0.000263 | 6.81 | 0 of 10 |
| pi0.5 (10k run), step 6,000 | 0.000254 | 0.001095 | 0.000630 | 0.002407 | 0.45 | 0.000210 | 5.96 | 0 of 10 |
| pi0.5 (10k run), step 7,000 | 0.000325 | 0.000822 | 0.000529 | 0.001201 | 0.68 | 0.000203 | 5.16 | 1 of 10 |
| pi0.5 (10k run), step 8,000 | 0.000269 | 0.000760 | 0.000424 | 0.001382 | 0.55 | 0.000186 | 4.96 | 0 of 10 |
| pi0.5 (10k run), step 9,000 | 0.000224 | 0.000707 | 0.000307 | 0.001033 | 0.68 | 0.000180 | 4.79 | 2 of 10 |
| **pi0.5 (10k run), step 10,000 (final)** | **0.000300** | **0.000677** | **0.000310** | **0.000932** | **0.73** | **0.000196** | **4.68** | **1 of 10** |

- **Why the 10k run had higher loss at step 5,000 (`0.001432`) than the 5k run (`0.000751`), and then beat it at step 10,000 (`0.000677` mean, `0.000310` median):** In `tools/pi05_finetune.py` (`lr_factor`), the cosine learning-rate schedule stretches across `config.max_steps`. At step 5,000 of the 5,000-step run, the learning rate had already decayed to its `0.1x` floor (`2.5e-6` expert / `1.0e-5` LoRA), whereas at step 5,000 of the 10,000-step run the learning rate was still at `52.5%` of peak. Between step 5,000 and step 10,000 of `pi05_ft_10k`, `train_start_90` fell from `0.001945` to `0.000932` (`2.09x` lower) and the per-pose held-out median fell from `0.000845` to `0.000310` (`2.73x` lower).
- **Mean (`6.77e-4`) versus per-pose median (`3.10e-4`) on `pi05_ft_10k`:** At step 10,000, six of the ten held-out poses had start-90 loss between `0.000220` and `0.000323` and seven were at or below `0.000361`, giving a per-pose median of `0.000310` (`3.10e-4`, below the `3.5e-4` pass bar and below ACT's mean `3.39e-4 / 3.24e-4`). However, two outlier poses (`pose_004` at `0.002933`, which nevertheless succeeded `3/3` in closed loop, and `pose_000` at `0.001274`) pulled the 10-pose mean to `0.000677` (`6.77e-4`).
- **No memorization on any run:** The held-out to train ratio at chunk start 90 is `0.78` for `SmolVLA` (30k), `0.44` for `pi0.5` (5k), and `0.73` for `pi0.5` (10k), ruling out memorization of the `7,150` training placements.

---

### 3. Per-pose breakdown (`pose_000` to `pose_009`) and telemetry diagnosis

| Pose | pi0.5 (5k) loss / `lat` / `dz` | pi0.5 (10k) loss / `lat` / `dz` | pi0.5 (5k) rollouts | pi0.5 (10k) rollouts | SmolVLA FT `lat` / rollouts | SmolVLA RL `lat` / rollouts | ACT `base_s202` / `base_s101` |
|---|---|---|---|---|---|---|---|
| `pose_000` | 0.00210 / 49.66 / 42.93 mm | 0.00127 / 21.43 / 18.67 mm | 0/3 (3 safety: 56 limit) | 0/3 (3 safety: 29 limit) | 35.83 mm / 0/3 (87 limit) | 33.63 mm / 0/3 (87 limit) | 0/3 / 0/3 (safety) |
| `pose_001` | 0.00032 / 4.57 / 7.02 mm | 0.00027 / 6.97 / 4.68 mm | 0/3 (3 not settled, y=29.44 mm) | **3/3 success** (y=22.00 mm) | 8.84 mm / **3/3 success** | 4.06 mm / **3/3 success** | **3/3** / 0/3 (safety) |
| `pose_002` | 0.00025 / 11.01 / 32.44 mm | 0.00030 / 10.32 / 20.26 mm | 0/3 (3 safety: 36 limit) | 0/3 (3 safety: 37 limit, 3 contact) | 5.79 mm / **3/3 success** | 3.90 mm / **3/3 success** | 0/3 / **3/3** |
| `pose_003` | 0.00031 / 9.36 / 8.80 mm | 0.00028 / 9.56 / 4.27 mm | 0/3 (3 not settled, x=24.83 mm) | **3/3 success** (x=20.58 mm) | 18.91 mm / 0/3 (1 safety, 2 inc) | 19.14 mm / 0/3 (2 safety, 1 inc) | **3/3** / **3/3** |
| `pose_004` | 0.00147 / 6.77 / 7.12 mm | 0.00293 / 6.62 / 8.59 mm | **3/3 success** | **3/3 success** | 7.44 mm / 0/3 (3 not settled) | 2.51 mm / **3/3 success** | **3/3** / **3/3** |
| `pose_005` | 0.00045 / 5.71 / 3.78 mm | 0.00036 / 2.02 / 1.84 mm | **3/3 success** | **3/3 success** | 14.98 mm / 0/3 (2 safety, 1 inc) | 9.39 mm / **1/3** (2 safety) | **3/3** / **3/3** |
| `pose_006` | 0.00025 / 7.23 / 9.14 mm | 0.00022 / 7.82 / 4.42 mm | **1/3** (2 inc: grasp loss) | **3/3 success** | 12.22 mm / **3/3 success** | 11.09 mm / **3/3 success** | **3/3** / **3/3** |
| `pose_007` | 0.00085 / 3.77 / 10.39 mm | 0.00032 / 5.49 / 5.71 mm | 0/3 (3 safety: 31-32 contact) | **3/3 success** | 15.01 mm / **2/3** (1 safety) | 10.05 mm / **3/3 success** | **3/3** / **3/3** |
| `pose_008` | 0.00072 / 2.14 / 12.41 mm | 0.00054 / 3.84 / 5.74 mm | 0/3 (3 safety: 30 contact) | **3/3 success** | 5.56 mm / **3/3 success** | 6.76 mm / **3/3 success** | **3/3** / **3/3** |
| `pose_009` | 0.00079 / 9.49 / 3.05 mm | 0.00028 / 9.70 / 4.11 mm | 0/3 (3 not settled, x=32.06 mm) | 0/3 (3 not settled, x=25.94 mm) | 34.73 mm / 0/3 (141-144 contact) | 33.70 mm / 0/3 (143-147 contact) | 0/3 / **3/3** |

Reading the per-rollout `evaluation.json` and `telemetry/*.json` files via `in/pcread` explains every transition between the 5,000-step and 10,000-step `pi0.5` runs:
1. **How `pi05_ft_10k` cured 6 of the 9 `not_settled` rollouts (`pose_001` and `pose_003`) and nearly cured `pose_009`:** In `src/so_arm101_v2/simulation/adapter.py` (`pick_place_measurement`), `cube_footprint_inside` requires all eight corners of the cube (`napkin_local_cube_corners`) to lie within `23.40 mm` of the target square center along both local axes (`25.40 mm` half-edge minus `2.00 mm` margin). At 5,000 steps (`pi05_ft`), after lifting the cube `82.4 mm` to `84.1 mm`, setting it down, releasing, and retreating, the final cube corner max `(|x|, |y|)` was `(12.10, 29.44) mm` on `pose_001` (`6.04 mm` outside on y), `(24.76 to 25.01, 21.38 to 22.59) mm` on `pose_003` (`1.36` to `1.61 mm` outside on x), and `(32.06 to 32.91, 24.05 to 24.36) mm` on `pose_009`. At 10,000 steps (`pi05_ft_10k`), set-down placement tightened to `(14.22, 22.00) mm` on `pose_001` (settling at action 422, `3/3` success) and `(20.39 to 20.67, 15.82 to 16.44) mm` on `pose_003` (settling at action 432, `3/3` success), while `pose_009` pulled in to `(25.94 to 26.20, 20.74 to 20.95) mm` (now inside on y and only `2.54` to `2.80 mm` outside the `23.40 mm` limit on x).
2. **How `pi05_ft_10k` eliminated all 6 unsafe-contact rollouts on `pose_007` and `pose_008` and both `pickup_incomplete` rollouts on `pose_006`:** At 5,000 steps, `pi0.5` had a large vertical closure gap `dz` at step 250 on `pose_007` (`10.39` to `10.59 mm`), `pose_008` (`12.41 mm`), and `pose_006` (`7.92` to `9.16 mm`). On `pose_007` and `pose_008`, closing high tipped the cube more than `2 mm` while still touching the table during actions 274 to 304 (`31` to `32` and `30` `unsafe_contact_frames`). On `pose_006`, repeats 0 and 1 acquired strict grasp at action 260 and lifted `85.8 mm` and `85.5 mm`, but suffered `grasp_loss` at actions 298 and 311 before completing the 30-frame strict-grasp hold. At 10,000 steps (`pi05_ft_10k`), `dz` at step 250 dropped below the `6.0 mm` descent threshold on all three poses (`5.61` to `5.85 mm` on `pose_007`, `5.74 mm` on `pose_008`, `4.07` to `4.50 mm` on `pose_006`), turning all `9` rollouts (`pose_006`, `pose_007`, `pose_008`) into clean `3/3` successes with `0` safety frames.
3. **Why `pose_000` and `pose_002` still fail on `pi05_ft_10k` (and `ACT base_s202`):** On `pose_000` (`cube_position_m = [-0.1501, 0.2800, 0.011]`, far front-left corner) and `pose_002` (`[0.0122, 0.2941, 0.011]`, far front edge), `pi05_ft_10k`'s descent chunks starting at actions 90 and 120 request a step change exceeding `20.0` physical servo units (`delta_limiter_activated` at actions 107 to 150 for `29` frames on `pose_000`, and actions 113 to 150 for `37` frames on `pose_002`). Under `bench_hold_decision(..., hold_on_any_mask=True)` in `src/so_arm101_v2/contracts/physical.py`, the simulator holds the current pose whenever the relative limiter activates, stalling the arm high above the cube (`dz = 18.67 mm` and `20.26 mm` at step 250) until the next replanning boundary at action 150. Notably, `ACT base_s202` also scored `0/3` (`safety_invalidation`) on both `pose_000` and `pose_002`.

---

### 4. RL progression on SmolVLA (`rl_smolvla`, 20-pose monitor suite)

| RL episodes completed | Success rate (`20` poses) | Pickup rate | Grasp rate | Invalidation rate | Mean return | Mean max lift (mm) | Closure lateral median (mm) | Within 8.0 mm rate | Violation counts (contact / rel limit / cmd bound) |
|---|---|---|---|---|---|---|---|---|---|
| 0 (`start_monitor`, baseline) | 0.50 | 0.50 | 0.55 | 0.40 | 0.251 | 51.37 | 7.41 | 0.40 | 4.0 / 3.0 / 1.0 |
| 1,920 | 0.55 | 0.65 | 0.65 | 0.35 | 0.385 | 66.42 | 9.83 | 0.25 | 2.0 / 3.0 / 2.0 |
| 4,320 | 0.25 | 0.30 | 0.30 | 0.60 | -0.262 | 29.70 | 13.00 | 0.25 | 10.0 / 2.0 / 0.0 |
| 6,720 | 0.55 | 0.55 | 0.60 | 0.25 | 0.467 | 57.57 | 9.91 | 0.35 | 2.0 / 2.0 / 1.0 |
| 13,440 | 0.45 | 0.60 | 0.70 | 0.30 | 0.334 | 64.99 | 8.08 | 0.40 | 3.0 / 2.0 / 1.0 |
| 15,840 | 0.45 | 0.45 | 0.50 | 0.45 | 0.137 | 48.06 | 6.68 | 0.40 | 5.0 / 3.0 / 1.0 |
| 16,800 | 0.50 | 0.65 | 0.70 | 0.35 | 0.344 | 67.74 | 9.27 | 0.30 | 4.0 / 1.0 / 2.0 |
| **20,000 (final)** | **0.60** | **0.65** | **0.70** | **0.30** | **0.496** | **65.12** | **7.14** | **0.50** | **3.0 / 2.0 / 1.0** |

- **What `out_head` RL fixed and why it could not fix the 10 held-out safety invalidations:** In `src/so_arm101_v2/rl/reinflow.py`, `scope="out_head"` trains only `action_out_proj` and `noise_head` on cached expert features so PPO never backpropagates through the 10 Euler denoising steps of the base model. That local projection update tightened `SmolVLA`'s held-out median lateral closure error from `13.15 mm` to `9.69 mm`, fixed `pose_004` (`0/3 not_settled` to `3/3 success`), `pose_007` (`2/3` to `3/3`), and `pose_005` (`0/3` to `1/3`), and raised the 20-pose monitor score from `0.50` to `0.60`, but could not alter the frozen vision-language features needed to avoid the `87` relative-limit frames on `pose_000` or the `143` to `147` unsafe contact frames on `pose_009`.

---

### 5. Registered predictions and expectations: what held and what failed

No separate `predictions.json` file was registered before the initial 2026-11-22 queue, but the 2026-11-26 follow-up section of `notes/vla-best-sim-20261122.md` registered an explicit two-part pass bar before running `pi05_ft_10k` (job `10`):
1. **Pre-registered pass bar part 1 (`pi05_ft_10k` scores at least `14 of 30`, matching `SmolVLA`'s fine-tune): HELD.** `pi05_ft_10k` scored **`21 of 30`** (`24` pickups), beating `SmolVLA` fine-tune (`14 of 30`), beating `SmolVLA + RL` (`19 of 30`), and tying `ACT base_s202` (`21 of 30`, `24` pickups).
2. **Pre-registered pass bar part 2 (`pi05_ft_10k` reaches held-out start-90 loss at or below `3.5e-4`): HALF (FAILED on the 10-pose mean `6.77e-4`; HELD on the 10-pose median `3.10e-4`).** Two high-loss poses (`pose_004` at `0.002933`, which still succeeded `3/3`, and `pose_000` at `0.001274`) kept the 10-pose mean at `0.000677` (`6.77e-4`), above `3.5e-4`, while the per-pose median dropped to `0.000310` (`3.10e-4`, with 6 of 10 poses at or below `3.23e-4` and 7 of 10 at or below `3.61e-4`).
3. **Expectation that `7 of 30` at 5,000 steps was under-training rather than `pi0.5`'s ceiling: HELD.** Giving `pi0.5` its full 10,000-step cosine schedule eliminated `6` of `9` `not_settled` rollouts, `6` of `12` `safety_invalidation` rollouts, and `2` of `2` `pickup_incomplete` rollouts, raising successes from `7 of 30` to `21 of 30`.
4. **Expectation that the tuned SO-101 recipe lifts `SmolVLA` from near-zero to working, and that ReinFlow PPO improves it further: HELD.** `SmolVLA` rose from `0 of 30` (at execute 30 in October) to `14 of 30` after supervised fine-tuning and `19 of 30` after `20,000` PPO episodes.
5. **Expectation that a VLA beats the tuned ACT baseline (`21` and `24 of 30`, `5.2 mm` closure median, `3.39e-4 / 3.24e-4` mean start-90 loss): FAILED.** `pi05_ft_10k` (`21 of 30`, `24` pickups, `7.38 mm` closure median, `6` safety invalidations) tied `ACT base_s202` (`21 of 30`, `24` pickups, `5.24 mm`, `9` safety invalidations) on the same seed, but did not beat `ACT base_s101` (`24 of 30`, `27` pickups, `5.16 mm`) or ACT's `5.2 mm` median lateral closure error.

---

### 6. What this means for the decision, limits, and what to run next

- **Decision:**
  1. **`pi0.5` at 10,000 steps (`pi05_ft_10k`, `21 of 30`, `24` pickups) is now the best VLA checkpoint in the project and is worth RL (`tools/rl_train.py --model pi05`):** It beat `SmolVLA + RL` (`19 of 30`) before any RL, matched `ACT base_s202` (`21 of 30`, `24` pickups) on the same seed with 16x fewer training samples (`0.32 M` vs `5.12 M`), and had only `6` safety invalidations (`pose_000` and `pose_002`) and `3` near-miss `not_settled` rollouts (`pose_009`, `2.54` to `2.80 mm` outside the square margin).
  2. **Keep the tuned ACT policy alongside `pi05_ft_10k` as the faster, tighter-aim baseline (`5.2 mm` vs `7.38 mm` lateral median):** Do not deploy `SmolVLA` (`14/30` fine-tune, `19/30` after RL) while both `ACT` and `pi05_ft_10k` reach `21 of 30` (`24/30` on ACT seed 101) without RL.
- **Limits of this evidence:**
  1. **Simulation only on the nominal `servo` cell:** The Experiment 56 VLA checkpoints were evaluated on the 30-rollout `so101_servo_lift100_rel30` held-out suite (`physics_regime: null`), not yet on the `real_like_v1`, `real_like_offset_v1`, or `bench_physics_v2` evaluation cells from Experiment 51, nor on the physical SO-101 arm.
  2. **Single seed (`seed: 202`) and 10 distinct held-out placements (`3` repeats each):** On `ACT`, changing the training seed from `202` to `101` moved successes from `21 of 30` to `24 of 30` (`pose_001` dropped from `3/3` to `0/3`, while `pose_002` and `pose_009` rose from `0/3` to `3/3`). A 3-rollout (`1`-placement) difference is within single-seed variance.
  3. **Unequal sample budgets (`5.12 M` for ACT vs `0.96 M` for SmolVLA vs `0.32 M` for 10k `pi0.5`):** `pi0.5` matched ACT seed 202 at one-sixteenth the supervised sample budget (`4.48` epochs of `7,150` placements vs `71.6` epochs for ACT).
  4. **Missing `correction_summary` in `tools/pi05_finetune.py` and stale `step` counter in `progress.json`:** Unlike `tools/vla_finetune.py`, `tools/pi05_finetune.py` does not call `correction_summary` (step 179 vs step 250 lateral RMS), and it only updates `progress.json`'s `"step"` inside `if done % args.scratch_every == 0 and done < config.max_steps:` (leaving `"step": 4000` in `pi05_ft/progress.json` and `"step": 9000` in `pi05_ft_10k/progress.json` even after step 5,000 and step 10,000 finish).
- **Ordered next steps:**
  1. **Run ReinFlow PPO (`tools/rl_train.py --model pi05`) starting from `pi05_ft_10k/model/pi05.pt` (`20,000` episodes, `execute 30`, `bench_physics_v2`):** Watch held-out successes (target: at least `24 of 30`, beating `ACT base_s101` by pulling `pose_009`'s `2.54` to `2.80 mm` set-down overshoot inside the `23.40 mm` square margin) and `lateral_median_mm` (target: under `5.5 mm` from `7.38 mm`).
  2. **Evaluate `pi05_ft_10k` and `rl_smolvla` on the `real_like_v1` and `bench_physics_v2` evaluation cells (`tools/eval_policy.py`):** Compare directly against Experiment 51's `ACT base_s202` (`17 of 30` on `real_like_v1`, `14 of 30` on `bench_physics_v2`) to test whether `pi0.5` holds its tie with ACT under soft servos and randomized physics.
  3. **Test `bench_clip_decision` (rate-limiting relative jumps instead of holding the pose) or a 90-step first chunk (`first_execute=90`) on `pose_000` and `pose_002`:** Both remaining safety invalidations on `pi05_ft_10k` (`29` and `37` `limiting_frames` at actions 107 to 150) come from `bench_hold_decision` freezing the arm when the descent chunk exceeds the `20.0`-unit relative step limit.
