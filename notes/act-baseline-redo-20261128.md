# The tuned ACT baseline, done properly (2026-11-28)

Experiment 63, a full redo of experiment 51. Queue: `simulation_code/queue_act_baseline_redo_20261128.sh`. Results
folder: `artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/act_baseline_redo_20261128` (`selection.json`,
`matrix.json`, `gate.json`). Everything above "Results" was written before any run started, except the parts dated
2026-11-29: that day the two joint-offset arms were withdrawn before they ran, and a teacher-label arm was designed to
take their place (section "The teacher-label arm"). Nothing else was changed.

## Why it is redone

Every ACT (Action Chunking Transformer, the image-to-joint-commands network) trained since Nov 18 uses the settings
experiment 51 called "tuned": learning rate 1e-4, backbone learning rate 1e-5, KL weight 10, 40,000 steps. That choice
does not stand on what 51 measured:

- The sweep ranked 8 of the 18 combinations, at 15,000 steps, on one seed.
- Its winner diverged at 40,000 steps, so the short ranking said nothing about a full-length run.
- The settings kept were fifth of eight in that ranking.
- Each policy was scored on 30 rollouts, which are 10 placements tried three times.

Experiments 53, 58 and 59 trained on these settings, and experiment 56 compared the big pretrained models against
them. The user's rule of 2026-11-28 (AGENTS.md, "Experiments are designed on their merits") is that a design is not
shaped by time or GPU limits. This is the design 51 should have had.

## The design

Same data, scene and network as experiment 51: `offset_prevcmd_20261118/capture_v2` (7,150 placements, a frame every
30 actions, servo strength drawn per episode), the slow-release 100 mm lift scene on the measured servos, batch 128.
The trainer's default speed path is used for every run (`notes/training-speed-20261128.md`), so nothing here is
compared with a run from before that change.

1. **Sweep.** All 18 combinations of learning rate {3e-5, 1e-4, 3e-4}, backbone learning rate {1e-5, 3e-5, 1e-4} and
   KL weight {1, 10}. Every one at the full 40,000 steps, on three seeds (202, 101, 303). 54 runs.
2. **Evaluation.** Every policy runs 100 unseen placements on each of the four cells of experiment 51 (the measured
   servos; real-like servos; real-like servos with joint offsets; randomized physics), replanning every 30 actions.
   That is 1,200 rollouts per setting over its three seeds, against 30 in experiment 51.
3. **Length.** The chosen setting is also trained at 80,000 steps on the three seeds.
4. **Previous commands**, on the chosen setting and length, three seeds: the last three commands as an input,
   against base (the chosen setting's own three runs).

   *Changed 2026-11-29.* This step was the 2x2 of experiment 51: base, previous commands, joint offsets (trained on
   `capture_v3`, random offsets of up to 3 degrees per episode), and both. The two offset arms (`off`, `offprev`) were
   withdrawn before either ran. `capture_v3` adds the offset to the readings and takes it off the commands while the
   arm starts in the true reset pose, so the offset cancels; experiment 60 (`notes/zero-shift-20261129.md`) showed
   that the real arm's case is the other one, where the readings match the start pose and the true pose is shifted.
   An arm trained on `capture_v3` would have answered a question nobody is asking. `capture_v3` itself was recorded
   (job 291) and stays on disk, unused.

## The rules, written first

- **Which setting.** Settings where any seed diverges are out (a loss that is not finite, or a final held-out loss
  more than ten times its minimum). The rest are ranked by pooled successes over the four cells and three seeds. The
  top setting replaces today's settings only if it beats them by more than two standard errors of the difference,
  The standard error is the larger of two: the one from the spread of the three per-seed totals, and the binomial
  one for the pooled counts (three seeds can agree by luck, and a near-zero spread must not let a small lead win).
  Otherwise today's settings stay. If today's settings themselves diverge, the top setting replaces them.
- **Ties** in pooled successes go to pickups, then to the lower mean held-out loss.
- **The test placements** are a new set of 100 for this scene (suite seed 41, checked with the teacher), because the
  teacher completes only 80 of the 100 placements of the older probe suite on the 100 mm lift scene.
- **Which length.** 80,000 steps replaces 40,000 by the same rule.
- **Previous commands** "helps" a cell if it beats base by more than two standard errors there, pooled over seeds.
  The cell that matters is the one it was built for: randomized physics. (Until 2026-11-29 this rule also covered
  the two offset arms, on the real-like-with-offsets cell.)
- Held-out loss at chunk start 90 is reported beside every count and decides nothing by itself.

## The gate

After the report, `tools/act_baseline_gate.py` writes `gate.json`: the chosen settings and length, whether they differ
from today's, the numbers behind it, and which finished experiments it recommends redoing. Experiments 64 and 65 (the
redos of 58 and 59) read their settings from this file when their jobs start, so they cannot end up on stale
settings. If the settings change, the gate recommends redoing experiment 53; that decision is the user's. Experiment
56's ACT rows are replaced by this experiment's base runs either way.

## What it costs

63 trainings (54 + 3 at double length + 9 for the 2x2, the base arm reused) and 264 evaluation cells of 100
placements, on the one RTX 3090, one job at a time. Since 2026-11-29: 57 trainings and 240 cells without the two
offset arms (about 12 hours less at 40,000 steps: a training measured 1 h 40 min and a policy's four cells 24 min),
before the teacher-label arm below is added. The measured time is in the Results section once the rehearsal
has run. It blocks the planned experiments 66 to 72 and everything else on that GPU until it finishes. Nothing was
cut to make it fit.

## Predictions (registered in `act-baseline-redo-20261128-predictions.json`)

1. Today's settings stay: no setting beats them by more than two standard errors.
2. At least one setting with learning rate 3e-4 diverges on at least one seed.
3. 80,000 steps does not beat 40,000 by the rule.
4. Previous commands does not help in the cell it was built for. (As registered it also said the same of joint
   offsets; that half is withdrawn with the arms, unread.)
5. The three seeds of today's settings differ by at least 30 successes of 400 between best and worst.

## The teacher-label arm (designed 2026-11-29; NOT queued, waiting for the user's go-ahead)

**Why.** With the true start pose shifted, a policy can only know where its jaw really is from the image. The
scripted teacher (the hand-written controller that plans from the simulator's true state) never misses, so its
demonstrations hold no example of a jaw that is off-centre and has to be brought back. The idea: let the policy
drive in a simulator whose true start pose is shifted, and have the teacher, which knows the true pose, write down
the right command at every state the policy reaches. Train on those labels and repeat.

**What the tooling can do today (checked 2026-11-29).** Not this. The perturbed-teacher capture of Nov 5
(`tools/capture_placements.py --perturb-teacher-mm`) has the teacher drive every step; it only labels states the
teacher itself was steered into, and its label is the teacher's clean plan read off by step number. No bench code
lets a learned policy drive while the teacher labels. The August `simulation/correction.py` hands control to the
teacher on the old fixed-cube task and stores no images. What makes this buildable: the teacher is a plan solved
once at reset from the true cube and arm pose and read by step number, and it already adds the joint offset to its
commands (`privileged.py`, `_act_from_plan`). So it can run silently beside a policy and say, at each step, "by now
the readings should be here". Before the jaws touch the cube that is the right correction. After contact it is not
(the plan cannot wait or re-grasp), so only pre-contact rows are labelled.

**To build** (CPU work, tests with it):
- a training regime `bench_physics_v4`: the ranges of `bench_physics_v2` plus a joint offset of up to 5 degrees per
  joint with `joint_offset_pose` (the true start pose shifted). 5 and not 3, because the largest test cell is 5
  degrees and the level check (experiment 70) has not yet bounded the real error;
- a policy-driven capture in `simulation/oracle.py` (`capture_placements.py --driver-checkpoint`): the policy's
  commands are executed, the teacher's are stored as the label, images at every 30th action as in the clean
  captures, episodes kept whether or not they succeed, labels up to the action where the jaws close;
- the teacher's reset must not move the arm (it clips and rewrites the start pose today), and its servo compensation
  must not wind up on the policy's error;
- **a label check before any training**: at a random pre-contact step of a policy-driven episode, hand control to
  the labels and count pickups. If the teacher cannot finish from where the policy left the arm at close to its own
  rate (27 of 30), the labels are wrong and nothing is trained on them.

**Arms** (chosen setting and length, seeds 202, 101, 303, no previous commands):
- `shift`: trained on `capture_v4`, 7,200 placements recorded by the teacher under `bench_physics_v4`. This is the
  plain retrain that journal experiment 77 planned. It is here because without it a win for the labels cannot be
  told from a win for simply training with the pose shifted.
- `label1`: `capture_v4` plus round 1 of labels: each seed's `shift` policy drives 2,400 new placements under
  `bench_physics_v4`, replanning every 30 actions; trained from scratch on both.
- `label2`: round 2: each seed's `label1` policy drives 2,400 more; trained from scratch on `capture_v4` and both
  rounds. Two rounds are fixed in advance. A third is proposed to the user only if `label2` beats `label1` by the rule.
- Optional control `shift_more`: `capture_v4` plus 4,800 more teacher-driven placements, the same amount of extra
  data as `label2` without the policy at the wheel. It separates "policy-visited states" from "more data".

**Cells.** The four of this experiment plus experiment 60's three (`real_like_zero_shift_1p5deg_v1`, `_3deg_v1`,
`_5deg_v1`), 100 placements each. Base and the previous-commands arm are also scored on the three new cells
(evaluation only; their trainings are not touched).

**Decision rule.** Successes pooled over the 3 and 5 degree cells and the three seeds (600 rollouts per arm), the
same two-standard-error rule as above.
- The labels work if `label2` beats `shift`. Then the recipe for the real arm is shifted pose plus teacher labels.
- If `shift` beats base and `label2` does not beat `shift`, training with the pose shifted is enough.
- If neither beats base, a joint-zero error of this size is not what limits the policy in simulation, and the live
  misses need another cause.
- Guard: an arm that loses to base by more than two standard errors on the two cells without a shift (`servo`,
  `servo_real_like_v1`, pooled) is not adopted, whatever it gains.
- Reported beside it and deciding nothing: the height error of the jaws at closing (experiment 60's `dz`).

**What is not known yet.** Experiment 60's first scoring was wrong and its rerun (tsp 637 to 666) had not finished
when this was written. Re-scored by OpenClaw (not checked), the eight policies of experiment 51 pick up 153 of 240
with no shift, 159 at 3 degrees and 149 at 5: almost no loss. If the rerun confirms that, base has little to recover
in these cells and the third outcome above is the likely one; what would still be measured is the height error.

**Cost** (40,000 steps; measured: a training 1 h 40 min, a 100-placement cell 6 min, `capture_v3` 2 h 40 min):
`capture_v4` 2.7 h; `shift` 7 h; each label round 14 h (three captures of 2,400 policy-driven placements at about
2.4 h, three trainings, 21 cells); the three new cells for base and previous commands 1.8 h; checks 0.5 h. About
40 h, or 28 h more than the two arms it replaces. The control adds 9 h. At 80,000 steps add about 15 h.

**Predictions** are in the predictions file under `teacher_label_arm`.

## Results

(not run yet)
