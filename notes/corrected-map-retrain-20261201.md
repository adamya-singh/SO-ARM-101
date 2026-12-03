# The ACT retrained on the corrected joint map (2026-12-01)

Experiment 77. Queue: `simulation_code/queue_corrected_map_retrain_20261201.sh`. Results folder:
`artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/corrected_map_retrain_20261201` (`report.json`).
Everything above "Results" was written before any run started. The experiment is prepared and rehearsed but NOT in
the GPU queue: the user sends it from the Agentic Journal when he wants it (decision of 2026-12-01).

## Why

The bubble-level check (experiment 70, `notes/level-check-20261201.md`) found the joint map that ties servo readings
to the simulator's joint angles wrong by +9.67 degrees at the shoulder lift, +8.35 at the elbow and -17.45 at the
wrist flex. The errors nearly cancel at the wrist, so the camera pointed the right way, but the real gripper sat 26
to 51 mm from where the simulator put it. Every capture and every policy so far was made on that geometry, including
the ACT that ran live in November (7 carries in 17 runs, the misses high and short). A corrected map,
`measured_20261201_so101`, cut the cube-position disagreement in November's live frames from 18.0 to 3.6 mm.

## The design

- **Scene.** `bench_pick_replace_v1_so101_servo_lift100_rel30_m1201`: the slow-release, 100 mm lift scene on the
  measured servos, with the corrected joint map (start pose and shoulder limit follow from the map) and the servo
  model re-fitted through it on 2026-12-01 (below). Scene hash `f131eeb06a7b1667`. The survey pose keeps its designed view (the user's choice): the real arm is driven to different
  readings than before, the camera ends where the design intended. The scripted teacher passes its certification on
  this scene (30 of 30).
- **Data.** 7,200 placements, a frame every 30 actions, randomized physics v2, recorded the way experiment 63's
  capture was; its own held-out set (seed 8).
- **Training.** ACT, three seeds (202, 101, 303), at the settings experiment 63's gate has chosen when each training
  starts; today's settings (learning rate 1e-4, backbone 1e-5, KL weight 10, 40,000 steps) if that gate is not
  written yet. Each run records which it used. Three seeds because seeds have differed by a factor of two before.
- **Scoring.** Each policy on 100 unseen placements (seed 41, screened with the teacher on this scene) in three
  conditions: measured servos, real-like servos, randomized physics; replanning every 30 actions.

## What is not redone here, and why it matters

Updated 2026-12-02, before any run. Two of the four open points of 2026-12-01 are closed, two remain.

- **The servo model: redone.** It had been fitted by replaying real runs through the old-map scene, and a re-fit
  from the old recordings through the corrected scene fitted worse. On 2026-12-01 the arm was probed again and the
  model re-fitted through the corrected scene: fitted on probe run 1, checked on probe run 3, where every joint is
  within 0.7 units rms (the worst is the elbow at 0.699;
  `experiments/level_check_20261130/servo_fit_20261201_newmap.json`). The scene carries this model, and the teacher
  passes its certification on it.
- **Pan: checked.** Its offset was moved a quarter turn after the shoulder part was reprinted. On 2026-12-01 it was
  checked against the camera with the cube on its ruler-set mark (`tools/cube_check.py`: sideways error of the cube
  as the camera sees it; 1 degree is about 5 mm at the cube). Pan is fine to about a degree. That figure is from the
  session that ran the check; no output file of it is kept in the repo.
- **The wrist camera's pose: NOT re-fitted.** In the simulator it was fitted in September together with the old joint
  zeros. The fitting tool does not work on the SO-101 scenes (over 110 px error under either map), so the camera is
  unchanged. The November frames agree to 3.6 mm with it as it is.
- **Guard heights** on the real arm (minimum jaw-tip height, workspace box) were set under the old map.

## The rules, written first

- **Candidate.** The seed with the most successes pooled over the three conditions (ties: pickups).
- **Accepted for a live trial** if the pooled success rate is within two standard errors of experiment 63's base arm
  on the old scene, or above it. The retrain is not meant to score higher in simulation: the simulator's task is the
  same, only its tie to the real arm changed. A clearly lower score would mean the new scene broke something.
- The live trial itself is a separate step with its own checks (above).

## Cost

One capture (about 3 h), three trainings (about 3 h 20 min each with the CUDA error workaround, 1 h 40 min without),
nine evaluation cells (6 min each), a rehearsal (about 20 min): about 14 GPU hours. Nothing was cut.

## Predictions (registered in `corrected-map-retrain-20261201-predictions.json`)

1. The pooled success rate is within two standard errors of experiment 63's base arm.
2. The teacher completes at least 95 of the 100 test placements on the new scene.
3. The three seeds differ by at least 25 successes of 300 between best and worst.
4. No seed diverges (a final held-out loss more than ten times its minimum).

## Rehearsal (2026-12-01 and 2026-12-02)

- **On the GPU, through the real queue** (jobs 305 to 307, 2026-12-01 20:35 to 20:41): the test placements were made,
  then every stage ran on toy sizes on scene `f131eeb06a7b1667`: 48 placements recorded, one ACT trained for 20
  steps (it wrote its `metrics.jsonl`), scored on 3 placements in each of the three conditions, report written.
  All jobs exited 0. The toy policy scored 0 of 3 everywhere, as a 20-step policy should. An earlier rehearsal
  (job 304) is void: the scene changed after it.
- **Against a fake queue** (`tools/queue_rehearse.sh 75`, 2026-12-02): 36 of 36 checks, the GPU rehearsal's marker
  among them. The plan is 10 jobs and about 14 GPU hours.

## Results

(not run yet)
