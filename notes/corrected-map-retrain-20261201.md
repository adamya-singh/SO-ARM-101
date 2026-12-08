# The ACT retrained on the corrected joint map (2026-12-01; redesigned 2026-12-07)

Key 9013 (formerly Experiment 77). Queue: `simulation_code/queue_corrected_map_retrain_20261201.sh`. Results folder:
`artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/corrected_map_retrain_20261201` (`report.json`).
Everything above "Results" was written before any run started. The experiment is prepared and rehearsed but NOT in
the GPU queue: the user sends it from the Agentic Journal when he wants it (decision of 2026-12-01).

## Why

The bubble-level check (experiment 64, `notes/level-check-20261201.md`) found the joint map that ties servo readings
to the simulator's joint angles wrong by +9.67 degrees at the shoulder lift, +8.35 at the elbow and -17.45 at the
wrist flex. The errors nearly cancel at the wrist, so the camera pointed the right way, but the real gripper sat 26
to 51 mm from where the simulator put it. Every capture and every policy so far was made on that geometry, including
the ACT that ran live in November (7 carries in 17 runs, the misses high and short). A corrected map,
`measured_20261201_so101`, cut the cube-position disagreement in November's live frames from 18.0 to 3.6 mm.

## Redesign (2026-12-07, before any run started)

Updated to incorporate Experiments 61, 62, and 63 before queueing:

1. **Compact no-VAE ACT (`d256_ff1024_e2_novae`, 14.0M):** Exp 61 showed the 17.3M CVAE encoder is unnecessary on the
   deterministic teacher (`+10/1200`), and Exp 62 showed `--dim-model 256 --dim-feedforward 1024 --n-encoder-layers 2 --no-vae`
   matches the 51.6M baseline (`607 vs 620` successes, `688 vs 687` pickups), cuts VRAM 56% (`2.23 GB`), and trains ~2x faster.
2. **Removed `CUDA_LAUNCH_BLOCKING=1`:** Post-`4336c63` bounded `pread` staging + `.wslconfig` resolved the WSL2/CUDA
   crash regime (validated across all 12 Exp 62 trainings). Dropping it + using the compact model cuts per-seed training
   from ~3.3 h to ~1.1 h.
3. **Two backbone-LR arms (`bb1e5` and `bb3e5`):** Exp 63's gate kept `backbone_lr = 1e-5` (`changed: false`), but
   `backbone_lr = 3e-5` beat `1e-5` in 6/6 pairs and led `base` by `+39/1200` on every seed and cell (just under the
   conservative `2 SE = 48.9` bar). Running both arms (3 seeds each) on the compact model costs less total GPU time
   (~12.4 h) than the original 1-arm 52M VAE plan (~14.0 h).
4. **Added 4th evaluation cell (`servo_real_like_offset_v1`) and updated predictions:** Matches Exps 61-63 matching the same four eval cells
   and tests residual zero-error robustness (pan ~1 deg, bubble level ~0.5 deg, un-refitted wrist camera). Replaced stale
   Prediction #3 (seed spread `>= 25/300`) after Exp 63 showed 100 distinct placements collapsed seed spread to `10/400`.
5. **Kept as-is:** `40,000` steps (Exp 63: `80,000` overfits randomized physics) and no `prev` command history (Exp 63:
   `+60` pickups, but `-3.4` to `-4.5 mm` downward `dz` bias doubling set-down unsafe contact).

## The design

- **Scene.** `bench_pick_replace_v1_so101_servo_lift100_rel30_m1201`: the slow-release, 100 mm lift scene on the
  measured servos, with the corrected joint map (start pose and shoulder limit follow from the map) and the servo
  model re-fitted through it on 2026-12-01 (below). Scene hash `f131eeb06a7b1667`. The survey pose keeps its designed view
  (the user's choice): the real arm is driven to different readings than before, the camera ends where the design intended.
  The scripted teacher passes its certification on this scene (30 of 30).
- **Data.** 7,200 placements, a frame every 30 actions, randomized physics v2, recorded the way experiment 63's
  capture was; its own held-out set (seed 8).
- **Training.** Compact no-VAE ACT (`--dim-model 256 --dim-feedforward 1024 --n-encoder-layers 2 --no-vae`, `lr 1e-4`,
  `40,000` steps), two arms (`bb1e5`: `backbone_lr 1e-5`; `bb3e5`: `backbone_lr 3e-5`), three seeds each (`202, 101, 303`).
- **Scoring.** Each of the 6 policies on 100 unseen placements (seed 41, screened with the teacher on this scene) in four
  conditions: `servo`, `servo_real_like_v1`, `servo_real_like_offset_v1`, `servo_bench_physics_v2`; replanning every 30 actions.

## What is not redone here, and why it matters

Two of the four open points of 2026-12-01 are closed, two remain.

- **The servo model: redone.** Probed again on 2026-12-01 and re-fitted through the corrected scene: fitted on probe run 1,
  checked on probe run 3, every joint within 0.7 units rms (worst: elbow at 0.699;
  `experiments/level_check_20261130/servo_fit_20261201_newmap.json`). Teacher passes 30 of 30.
- **Pan: checked.** Checked on 2026-12-01 against the camera with the cube on its ruler-set mark (`tools/cube_check.py`):
  fine to about a degree (no output file kept in repo).
- **The wrist camera's pose: NOT re-fitted.** Fitted in September with the old joint zeros; the fitting tool does not work
  on SO-101 scenes (>110 px error under either map), so the camera is unchanged. November frames agree to 3.6 mm as it is.
- **Guard heights** on the real arm (minimum jaw-tip height, workspace box) were set under the old map and must be updated
  before the live trial.

## The rules, written first

- **Candidate.** The individual run `(arm, seed)` with the most successes pooled over the four conditions (ties: pickups).
- **Accepted for a live trial** if the winning arm's pooled success rate over the four conditions is within two standard
  errors of experiment 63's base arm on the old scene, or above it.
- The live trial itself is a separate step with its own checks (above).

## Cost

One suite (0.1 h), one rehearsal (0.3 h), one capture (3.0 h), six compact trainings (1.1 h each = 6.6 h), six 4-cell
evaluations (0.4 h each = 2.4 h), report (0.0 h): **16 jobs, about 12.4 GPU hours** (less than the original 14.0 h plan).

## Predictions (registered in `corrected-map-retrain-20261201-predictions.json`)

1. `bb1e5` pooled success rate over 3 seeds x 4 conditions (`1,200` rollouts) is within 2 SE of experiment 63's base arm on the old scene (or above it).
2. The scripted teacher completes at least 95 of the 100 test placements on the corrected scene.
3. `bb3e5` beats `bb1e5` on pooled successes over `1,200` rollouts.
4. Seed-to-seed spread on `bb1e5` stays `<= 25` successes of `400` between best and worst seed.
5. No seed in either arm diverges (final held-out start-90 loss `<= 10x` its minimum).

## Rehearsal

- **2026-12-01 / 2026-12-02 (superseded by 2026-12-07 redesign).**
- **2026-12-07 (post-redesign):** GPU rehearsal (tsp 53) passed at 19:46 on scene f131eeb06a7b1667 (48 placements, both bb1e5 and bb3e5 compact 14M no-VAE ACTs trained 20 steps and scored on all 4 cells, report.json/report.md written, rehearsal_passed marker created). Fake-queue rehearsal (tools/queue_rehearse.sh 9013 --gpu-rehearsal-passed ...) passed 36 of 36 checks (16 jobs, 12.4 GPU hours).

## Results

(not run yet)
