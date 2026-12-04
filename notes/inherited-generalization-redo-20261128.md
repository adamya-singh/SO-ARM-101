# Is generalization inherited? The same test on matched data (2026-11-28)

Experiment 64, a redo of experiment 58. Queue: `simulation_code/queue_inherited_generalization_redo_20261128.sh`.
Results folder: `artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/inherited_generalization_redo_20261128`
(`report.json`). Everything above "Results" was written before any run started. The hypothesis, the two skills and
the measures are those of `notes/inherited-generalization-20261127.md`; this note says only what changes and why.

## Gate before queueing (2026-12-04)

**Status: `planned` (held, not queued).** Before queueing this experiment, decide which ACT architecture it should train:

- **Option A — New `--no-vae` / smaller-transformer policy** (from Experiments 61 and 62): Experiment 61 showed `--no-vae`
  matches the 52M VAE baseline (`630/1200` vs `620/1200`) while running ~1.36x faster, and Experiment 62 is testing
  smaller transformers on top of it. Updating this queue to the winning architecture would save substantial GPU time
  across 21 trainings without changing the scientific question, though it would require updating `train_args` / `settings`
  and re-running the rehearsal.
- **Option B — Old 52M VAE + big-transformer policy** (from Experiment 63's `gate.json`): keeps strict architectural
  continuity with Experiment 58 and Experiment 63, at the cost of ~50+ GPU-h (~2+ days).

`simulation_code/queue_inherited_generalization_redo_20261128.sh` enforces this gate and refuses to queue until the
choice is made and the gate is removed.

## Why it is redone

Experiment 58 came out "supported": the test policy reached the bar on soft servos and the control scored nothing.
Three things in its design keep that from being a clean answer:

- **The training captures were stored differently.** The stiff whole demonstrations (`cap2400`) keep a frame every 18
  actions; the other two captures keep one every 30. The policy replans every 30 actions, so it kept asking about
  moments the stiff capture never stored. The likely effect is a few millimetres more lift, on a result decided by
  whether the cube clears a 20 mm bar. The note of experiment 58 said the frames per episode were the same. They were
  not.
- **Two seeds** for test and control, one for everything else.
- **The floor and ceiling were old policies** trained on three times as many whole demonstrations, on one seed, and
  the floor's own data mixed the two frame spacings.

## What changes

- **One frame spacing everywhere.** A new stiff capture, `cap2400_s30`: 2,400 placements recorded exactly as `cap2400`
  was, stored every 30 actions. The trainer now refuses to mix captures stored at different spacings.
- **One input scaling for every arm.** The statistics that scale the inputs and commands are computed once, from all
  three captures, and given to every run. Left alone, each arm scales by its own data, and the arms that only ever
  saw stiff servos would clip a soft elbow's readings slightly. That is a difference in scaling, not in what was
  learned. Experiment 65 uses the same file.
- **Three seeds** (202, 101, 303) for every arm.
- **The floor and ceiling are trained here**, at three seeds, and twice: on all their data as before, and on the same
  2,400 whole demonstrations test and control get.
- **Settings and length come from experiment 63's gate** (`act_baseline_redo_20261128/gate.json`), read when each job
  starts.
- **A second lift bar.** Pickups are reported at 15 mm next to the contract's 20 mm, recomputed from the stored
  traces with the contract's own rule (a clean two-sided grasp held for 30 frames at or above the bar).

| Policy | Whole demonstrations | Approach-only (cut at action 250) | Seeds |
|---|---|---|---|
| floor | 7,200 stiff (`cap4800` + `cap2400_s30`) | none | 3 |
| floor, matched | 2,400 stiff (`cap2400_s30`) | none | 3 |
| control | 2,400 stiff (`cap2400_s30`) | 4,800 stiff (`cap4800`) | 3 |
| **test** | 2,400 stiff (`cap2400_s30`) | 4,800 across servo strengths (first 4,800 of `capture7200`) | 3 |
| test with all the data | 7,200 stiff | all 7,143 across servo strengths | 3 |
| ceiling, matched | first 2,400 across servo strengths | none | 3 |
| ceiling | all 7,143 across servo strengths | none | 3 |

Every policy runs the 100 probe placements on the stiff and the soft scene, replanning every 30 and every 90 actions,
with the elbow-swap probe, as in experiment 58.

## Decision rule (unchanged, now on three seeds)

Successes of 100 on the soft scene, replanning every 30, mean of the three seeds, at the contract's 20 mm bar.

- **Supported:** test at least 38 and control under 20.
- **Refuted:** test under 20.
- **In between:** anything else.

The 15 mm reading is reported beside it and decides nothing. If the two bars disagree, that is the finding: the
approach is inherited and the lift is not.

## What it costs

One capture of 2,400 placements (CPU and rendering), 21 trainings and 84 evaluation cells of 100 placements, after
experiment 63 on the one RTX 3090. The measured time is in the Results section once the rehearsal has run. Nothing
was cut to make it fit.

## Predictions (registered in `inherited-generalization-redo-20261128-predictions.json`)

1. On soft servos test gets to the cube at least 60 times in 100 and control under 20.
2. With matched captures test no longer clears the 20 mm bar often enough: under 38 successes on soft servos.
3. At the 15 mm bar test picks the cube up at least 60 times in 100 on soft servos.
4. Test keeps at least 70 successes of 100 on stiff servos, replanning every 30.
5. The run with all the data scores at least as high as test on soft servos.
6. The matched floor scores under 20 on soft servos, and the matched ceiling scores above test.

## Results

(not run yet)
