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

<!-- written by OpenClaw from the queue's files, 20261206T153143; not reviewed -->
## Results (2026-12-06)

### Decision and headline

**Decision framed.** The result decides whether to replace today's Action Chunking Transformer (ACT, the 51.6M-parameter image-to-joint-commands policy) baseline settings (learning rate `1e-4`, backbone learning rate `1e-5`, KL weight `10`, `40,000` steps), whether to add the last three commands as an extra state input (`prev`), and whether Experiment 53 needs to be redone.

**Outcome (`gate.json`).** **Today's settings stay** (`changed: false`, `redo_recommended: []`). All 60 training runs (54 sweep runs across 18 settings x 3 seeds, 3 double-length runs at `80,000` steps, and 3 previous-commands runs) and all 240 evaluation cells of 100 unseen placements (24,000 closed-loop rollouts on suite seed 41 at execute 30) finished cleanly. Under the pre-registered two-standard-error rule (`D > 2 * SE(D)` where `SE(D)` is the larger of seed-spread SE and binomial SE):

- **Sweep:** Top setting `lr1e-4_bb3e-5_kl10` scored `659 / 1200` pooled successes (`720` pickups) against today's `lr1e-4_bb1e-5_kl10` at `620 / 1200` (`687` pickups). The lead `D = +39` is below `2 * SE = 48.86` (binomial floor `SE = 24.43` > seed-spread `SE = 17.12`), so today's settings stay.
- **Length:** `80,000` steps on today's settings scored `651 / 1200` (`704` pickups) against `620 / 1200` at `40,000` steps. The lead `D = +31` is below `2 * SE = 49.27` (seed-spread `SE = 24.64` > binomial `SE = 24.44`), so `40,000` steps stays.
- **Previous commands (`prev`):** On its pre-registered test cell (`servo_bench_physics_v2`, randomized servo stiffness and deadbands), `prev` scored `145 / 300` against `base`'s `142 / 300` (`D = +3`, below `2 * SE = 24.47` binomial). Across all four cells, `prev` scored `611 / 1200` against `620 / 1200` (`D = -9`, `2 * SE = 58.75` seed-spread). Yet `prev` achieved **60 more pickups** (`747` vs `687`) and lower offline loss (`2.32e-4` vs `3.26e-4`), then lost those extra pickups to post-pickup unsafe contact during set-down (`97` vs `45` rollouts) because it closes `3.4` to `4.5 mm` lower than the teacher.
- **Gate actions:** Because nothing changed, `redo_recommended` is empty (Experiment 53 does not need redoing, and Experiments 64 and 65 read `gate.json` automatically). Experiment 63's three base runs (`runs/lr1e-4_bb1e-5_kl10_steps40000_s{202,101,303}`) replace Experiment 51's two-seed, 30-rollout ACT rows in Experiment 56 with no retraining needed.

**Measured timing and cost.** Rehearsal full 100-placement cell (`servo_real_like_v1`): `337.7 s` (`5.6 min`). Actual 240 evaluation cells: median `381.9 s` (range `336.1` to `918.0 s`), total `25.7 h`. Actual 57 trainings at `40,000` steps: median wall time `97.9 min` (range `14.6` to `131.5 min`, median throughput `923.5 samples/s`, range `581.5` to `1,020.2 samples/s`; the lowest wall times are resumed attempts). Actual 3 trainings at `80,000` steps: `219.5`, `230.5`, and `232.5 min` (`755.9` to `833.2 samples/s`). `capture_v3` (recorded in job 291, left unused after the Nov 29 withdrawal of the readings-only offset arms): `9,707 s` (`2.7 h`, `7,150` episodes, `114,400` frame rows).

---

### Pre-registered predictions (`act-baseline-redo-20261128-predictions.json`)

Five predictions were registered on 2026-11-28 for the queued experiment (4 held, 1 failed). Six additional predictions were registered on 2026-11-29 for the unqueued `teacher_label_arm`; because that arm was never queued, all six remain open.

| # | Prediction ID | Pre-registered claim | Observed evidence | Verdict |
|---|---|---|---|---|
| 1 | `settings_stay` | Today's settings (`lr 1e-4, bb 1e-5, KL 10`) stay: no setting beats them by more than 2 SE. | Top setting `lr1e-4_bb3e-5_kl10` leads `659` vs `620` (`D = +39 <= 2 SE = 48.86`, binomial SE `24.43`). | **held** |
| 2 | `high_lr_diverges` | At least one setting with `lr 3e-4` diverges on at least one of the three seeds. | `lr3e-4_bb1e-4_kl1` diverged on all 3 seeds `[202, 101, 303]`; `lr3e-4_bb1e-4_kl10` diverged on 2 seeds `[101, 303]` (and `lr1e-4_bb1e-4_kl1` diverged on seed `303`). | **held** |
| 3 | `length_stays` | `80,000` steps does not beat `40,000` steps by more than 2 SE for the chosen setting. | `80,000` steps leads `651` vs `620` (`D = +31 <= 2 SE = 49.27`, seed-spread SE `24.64`). | **held** |
| 4 | `changes_do_not_help` | Previous commands does not beat base by more than 2 SE on randomized physics (joint-offsets half withdrawn unread on 2026-11-29). | `prev` scores `145` vs `142` of `300` on `servo_bench_physics_v2` (`D = +3 <= 2 SE = 24.47` binomial); `-9` pooled (`611` vs `620`). | **held** |
| 5 | `seed_spread` | The three seeds of today's settings differ by at least 30 successes of 400 between best and worst seed. | Today's settings scored `210, 200, 210` across seeds `202, 101, 303`: a spread of **`10`** of `400` (all 15 non-diverged settings spanned `2` to `20`). | **failed** |
| T1 | `label_check_passes` | Teacher-label arm: handed control at a random pre-contact step, teacher labels complete at least 24 pickups of 30. | Teacher-label arm was never queued. | **open** |
| T2 | `little_to_recover` | Teacher-label arm: base loses fewer than 30 successes of 300 from no-shift real-like to 3 deg shifted start. | Teacher-label arm was never queued (note: Experiment 60's rerun on 30 rollouts confirmed zero pickup drop at 3 deg). | **open** |
| T3 | `shift_helps_at_5` | Teacher-label arm: `shift` beats base by > 2 SE at 5 deg, and not at 3 deg. | Teacher-label arm was never queued. | **open** |
| T4 | `labels_add_nothing_by_rule` | Teacher-label arm: `label2` does not beat `shift` on pooled 3 and 5 deg cells. | Teacher-label arm was never queued. | **open** |
| T5 | `labels_fix_height` | Teacher-label arm: at 5 deg, median jaw height error at closing is lower for `label2` than `shift` on at least 2 of 3 seeds. | Teacher-label arm was never queued. | **open** |
| T6 | `no_cost_without_shift` | Teacher-label arm: neither `shift` nor `label2` trips the > 2 SE guard on no-shift cells. | Teacher-label arm was never queued. | **open** |

---

### 1. Full 18-setting sweep (40,000 steps, 3 seeds, 1,200 rollouts per setting)

Each setting trained for `40,000` steps (`batch 128`, `5.12 M` sample views) on `capture_v2` (`7,150` placements, stride `30`, randomized `bench_physics_v2`) across seeds `202`, `101`, and `303`, and was evaluated on 100 unseen placements (suite seed `41`) in four cells (`servo`, `servo_real_like_v1`, `servo_real_like_offset_v1`, `servo_bench_physics_v2`) at execute `30` (`400` rollouts per seed, `1,200` pooled). Offline held-out loss is mean squared error (MSE) at chunk start `90` (the first visual descent toward the cube) on 10 held-out placements, where `1` normalized unit = `pi` radians (`3.26e-4` MSE = `3.25 deg` RMS joint error; fixed-square working reference = `2.5e-6`; CNN-4800 reference = `3.6e-4`).

| Rank | Setting (`lr_bb_kl`) | Pooled succ / 1200 | s202 / s101 / s303 (spread) | Pooled pickups | Held-out start 90 mean | s202 / s101 / s303 | Diverged |
|---|---|---:|---|---:|---:|---|---|
| ref | Exp 51 base (`lr1e-4_bb1e-5_kl10`, 2 seeds x 30/cell) | 144 / 240* | 67 / 77 of 120* | 162* | 3.32e-04 | 3.39e-04 / 3.24e-04 / - | no |
| 1 | `lr1e-4_bb3e-5_kl10` | **659 / 1200** | 228 / 212 / 219 (16) | 720 | 3.13e-04 | 3.08e-04 / 3.21e-04 / 3.10e-04 | no |
| 2 | `lr1e-4_bb3e-5_kl1` | **657 / 1200** | 222 / 212 / 223 (11) | 719 | 3.16e-04 | 3.30e-04 / 3.34e-04 / 2.85e-04 | no |
| 3 | `lr3e-4_bb3e-5_kl10` | 644 / 1200 | 224 / 208 / 212 (16) | 692 | 4.07e-04 | 4.28e-04 / 3.95e-04 / 3.98e-04 | no |
| 4 | `lr1e-4_bb1e-4_kl10` | 642 / 1200 | 226 / 206 / 210 (20) | 690 | 3.07e-04 | 2.89e-04 / 3.25e-04 / 3.06e-04 | no |
| 5 | `lr3e-4_bb3e-5_kl1` | 639 / 1200 | 212 / 207 / 220 (13) | 694 | 3.93e-04 | 3.73e-04 / 3.63e-04 / 4.43e-04 | no |
| 6 | `lr3e-5_bb1e-4_kl1` | 628 / 1200 | 206 / 210 / 212 (6) | 693 | 4.89e-04 | 5.14e-04 / 4.33e-04 / 5.21e-04 | no |
| 7 | `lr3e-4_bb1e-5_kl1` | 628 / 1200 | 209 / 204 / 215 (11) | 685 | 4.29e-04 | 4.84e-04 / 4.27e-04 / 3.76e-04 | no |
| **8 (base)** | **`lr1e-4_bb1e-5_kl10` (today's, kept)** | **620 / 1200** | **210 / 200 / 210 (10)** | **687** | **3.26e-04** | **3.46e-04 / 2.90e-04 / 3.42e-04** | **no** |
| 9 | `lr1e-4_bb1e-5_kl1` | 619 / 1200 | 214 / 194 / 211 (20) | 694 | 3.35e-04 | 3.46e-04 / 3.15e-04 / 3.43e-04 | no |
| 10 | `lr3e-4_bb1e-5_kl10` | 607 / 1200 | 205 / 204 / 198 (7) | 671 | 4.34e-04 | 4.69e-04 / 4.35e-04 / 3.99e-04 | no |
| 11 | `lr3e-5_bb1e-4_kl10` | 600 / 1200 | 201 / 199 / 200 (2) | 667 | 4.85e-04 | 5.40e-04 / 5.00e-04 / 4.15e-04 | no |
| 12 | `lr3e-5_bb3e-5_kl10` | 589 / 1200 | 201 / 191 / 197 (10) | 665 | 4.39e-04 | 4.65e-04 / 4.57e-04 / 3.96e-04 | no |
| 13 | `lr3e-5_bb3e-5_kl1` | 588 / 1200 | 199 / 190 / 199 (9) | 668 | 4.60e-04 | 4.58e-04 / 4.72e-04 / 4.51e-04 | no |
| 14 | `lr3e-5_bb1e-5_kl1` | 551 / 1200 | 181 / 188 / 182 (7) | 645 | 4.70e-04 | 5.11e-04 / 4.14e-04 / 4.84e-04 | no |
| 15 | `lr3e-5_bb1e-5_kl10` | 537 / 1200 | 178 / 182 / 177 (5) | 627 | 4.88e-04 | 5.61e-04 / 4.15e-04 / 4.87e-04 | no |
| - | `lr1e-4_bb1e-4_kl1` | 429 / 1200 | 220 / 209 / 0 | 467 | 2.33e-02 | 3.48e-04 / 3.39e-04 / 6.93e-02 | **yes `[303]`** |
| - | `lr3e-4_bb1e-4_kl10` | 99 / 1200 | 99 / 0 / 0 | 121 | 1.20e-01 | 3.81e-03 / 1.66e-01 / 1.92e-01 | **yes `[101, 303]`** |
| - | `lr3e-4_bb1e-4_kl1` | 10 / 1200 | 0 / 0 / 10 | 21 | 3.48e-02 | 3.79e-02 / 4.54e-02 / 2.11e-02 | **yes `[202, 101, 303]`** |

\*Exp 51 base used the older 10-placement x 3-repeat suite (two seeds: 67 + 77 = 144/240 across the 4 cells), not comparable directly in raw rate to the harder 100-placement seed-41 suite.

**Factor structure across the 18 settings:**

| Factor & level | Non-diverged / total | Mean pooled successes (non-div) | Mean held-out start 90 (non-div) | Reading |
|---|---:|---:|---:|---|
| `lr = 3e-5` | 6 / 6 | 582.2 / 1200 | 4.72e-04 | Under-trains across all backbone rates (`537` to `628`). |
| `lr = 1e-4` | 5 / 6 | **639.4 / 1200** | **3.19e-04** | Best transformer learning rate; lowest offline loss. |
| `lr = 3e-4` | 4 / 6 | 629.5 / 1200 | 4.16e-04 | Higher offline loss and blows up when paired with `bb 1e-4`. |
| `bb = 1e-5` | 6 / 6 | 593.7 / 1200 | 4.14e-04 | 100% stable, conservative visual backbone updates. |
| `bb = 3e-5` | 6 / 6 | **629.3 / 1200** | **3.88e-04** | **100% stable and beats `bb 1e-5` in all 6 `(lr, kl)` pairs** (`+11` to `+52`, mean `+35.7`). |
| `bb = 1e-4` | 3 / 6 | 623.3 / 1200 | 4.27e-04 | Unstable whenever `lr >= 1e-4`: causes all 3 diverged settings. |
| `KL = 1` | 7 / 9 | 615.7 / 1200 | 4.13e-04 | Indistinguishable from `KL = 10` (`KL10 - KL1` mean `-7.7 / 1200` over 7 pairs; `+1` at base, `+2` at rank 1). |
| `KL = 10` | 8 / 9 | 612.2 / 1200 | 4.00e-04 | Matches Experiment 61's finding that ACT's VAE is unused on the deterministic teacher. |

**Nuance on `lr1e-4_bb3e-5_kl10` (#1, 659) vs `lr1e-4_bb1e-5_kl10` (base, 620).** Every seed of `lr1e-4_bb3e-5_kl10` (`228, 212, 219`) beat every seed of `base` (`210, 200, 210`), and it led in all four cells (`servo` `+8`, `real_like` `+15`, `real_like_offset` `+12`, `bench_physics_v2` `+4`) with fewer non-descended rollouts (`193` vs `250`) and more within-8mm closures (`758` vs `707`). Its seed-spread SE alone was `17.12` (`2 * SE = 34.23 < 39`), so the pre-registered binomial floor (`SE = 24.43`, `2 * SE = 48.86`) is specifically what kept today's settings in place. That floor worked as intended to block small ~3 percentage-point baseline churn on the old 52M VAE model, while marking `bb = 3e-5` as the single clean hyperparameter improvement to test on the newer compact architecture (Experiment 62).

**Divergence forensics (`bb = 1e-4` is the cliff edge).** Every single one of the 36 runs with `bb = 1e-5` or `bb = 3e-5` converged cleanly with zero gradient blow-ups, even at `lr = 3e-4`. All 6 diverged runs (and a 7th near-diverged run) occurred at `bb = 1e-4` with `lr >= 1e-4`:

| Run | Min held-out 90 (step) | Final held-out 90 | Ratio (final / min) | First `grad > 100` (step >= 2k) | Max `grad_norm` (step) | Pooled succ / 400 |
|---|---:|---:|---:|---|---:|---:|
| `lr1e-4_bb1e-4_kl1_s303` | `4.43e-04` (`10,000`) | `6.93e-02` | `156.5x` | step `18,600` (`121.4`) | `5.33e+07` (`39,000`) | `0 / 400` |
| `lr3e-4_bb1e-4_kl1_s202` | `6.11e-04` (`7,500`) | `3.79e-02` | `62.0x` | step `9,400` (`2,645.7`) | `2.29e+10` (`35,800`) | `0 / 400` |
| `lr3e-4_bb1e-4_kl1_s101` | `4.51e-04` (`20,000`) | `4.54e-02` | `100.6x` | step `16,000` (`121.1`) | `1.22e+07` (`27,200`) | `0 / 400` |
| `lr3e-4_bb1e-4_kl1_s303` | `7.90e-04` (`5,000`) | `2.11e-02` | `26.8x` | step `6,000` (`300.3`) | `6.20e+10` (`16,800`) | `10 / 400` |
| `lr3e-4_bb1e-4_kl10_s202`\* | `5.87e-04` (`10,000`) | `3.81e-03` | `6.5x` | step `14,400` (`381.7`) | `3.54e+09` (`21,800`) | `99 / 400` |
| `lr3e-4_bb1e-4_kl10_s101` | `5.42e-04` (`12,500`) | `1.66e-01` | `306.1x` | step `15,400` (`645.6`) | `8.78e+13` (`28,600`) | `0 / 400` |
| `lr3e-4_bb1e-4_kl10_s303` | `9.24e-04` (`5,000`) | `1.92e-01` | `207.4x` | step `7,800` (`16,633.5`) | `3.61e+14` (`27,400`) | `0 / 400` |

\*`lr3e-4_bb1e-4_kl10_s202` spiked to `0.180` held-out loss at step `20,000` and partially recovered under cosine decay to `3.81e-3` (`6.5x` min, `99/400`), below the `10x` cutoff on that seed while seeds `101` and `303` disqualified the setting. Notice that 4 of these 7 explosions began right around steps `14,400` to `18,600`, explaining why Experiment 51's `15,000`-step ranking picked `lr3e-4_bb1e-4_kl10` right before it collapsed.

---

### 2. Training length (`80,000` vs `40,000` steps on `lr1e-4_bb1e-5_kl10`)

| Arm & cell | Succ / 300 (s202/s101/s303) | Diff vs base (2 SE) | Pickups | Lifts >= 20 mm | Lat med (mm) | `|dz|` med (mm) | Within 8 mm | Safety frames |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `base` (`40k`), `servo` | 185 (60/60/65) | baseline | 203 | 236 | 3.93 | 1.16 | 220 | 10,272 |
| `base` (`40k`), `real_like_v1` | 146 (48/48/50) | baseline | 163 | 206 | 5.53 | 1.24 | 182 | 15,535 |
| `base` (`40k`), `real_like_offset_v1` | 147 (52/46/49) | baseline | 155 | 203 | 5.33 | 4.54 | 167 | 17,180 |
| `base` (`40k`), `bench_physics_v2` | 142 (50/46/46) | baseline | 166 | 205 | 8.21 | 2.46 | 138 | 14,956 |
| **`base` (`40k`), all 4 cells** | **620 / 1200 (210/200/210)** | **baseline** | **687** | **850** | **5.75** | **2.35** | **707** | **57,943** |
| `80k`, `servo` | 196 (66/68/62) | +11 (23.6 b) | 213 | 250 | 3.98 | 0.92 | 228 | 6,274 |
| `80k`, `real_like_v1` | 161 (54/54/53) | +15 (24.5 b) | 171 | 219 | 5.14 | 1.26 | 196 | 12,197 |
| `80k`, `real_like_offset_v1` | 160 (54/55/51) | +13 (24.5 b) | 170 | 221 | 5.44 | 4.17 | 180 | 12,764 |
| `80k`, `bench_physics_v2` | 134 (51/47/36) | -8 (28.1 s) | 150 | 190 | 9.34 | 3.19 | 118 | 13,270 |
| **`80k`, all 4 cells** | **651 / 1200 (225/224/202)** | **+31 (49.3 s)** | **704** | **880** | **5.98** | **2.39** | **722** | **44,505** |

**Offline generalisation curve over `80,000` steps (mean of 3 seeds):**

| Arm | Start 0 | Start 90 mean (deg RMS) | Start 90 median | Train start 90 | Ratio (`heldout / train`) | Starts 180/270/360 | Poses < 2.5e-4 |
|---|---:|---:|---:|---:|---:|---:|---|
| `base` (`40k`) | 2.47e-04 | 3.26e-04 (`3.25 deg`) | 1.69e-04 | 3.86e-04 | 0.86 | 1.44e-04 | `7, 7, 8` |
| `bb3e-5_kl10` (`40k`, #1) | 2.30e-04 | 3.13e-04 (`3.19 deg`) | 1.74e-04 | 2.69e-04 | 1.17 | 1.41e-04 | `8, 8, 8` |
| `80k` (`lr1e-4_bb1e-5_kl10`) | 2.43e-04 | 2.71e-04 (`2.96 deg`) | 1.85e-04 | 2.29e-04 | **1.25** | 1.43e-04 | `7, 6, 7` |
| `prev` (`40k`) | 2.24e-04 | **2.32e-04** (`2.73 deg`) | **9.95e-05** | 3.60e-04 | 0.65 | **1.20e-04** | `6, 7, 7` |

**Conclusion.** Doubling training from `40,000` to `80,000` steps does not clear the replacement bar (`+31` vs `49.3`). Worse, the split across cells shows why: `80,000` steps improves on the three fixed-servo cells (`+11`, `+15`, `+13`) while **degrading on randomized physics** (`-8`, lateral median `8.21 -> 9.34 mm`, within-8mm `138 -> 118`, seed `303` falling to `36/100`). In `heldout_curve.jsonl`, `train_start_90` continues falling past step `40,000` (`4.55e-4 -> 2.92e-4` on s202, `3.53e-4 -> 1.87e-4` on s101, `2.91e-4 -> 2.09e-4` on s303) while `heldout_start_90` mostly flattens (held-out/train ratio climbing to `1.56` on s101 and `1.37` on s303). Doubling GPU time (`3.8 h` vs `1.6 h`) buys mild overfitting rather than better robustness.

---

### 3. Previous commands (`prev`) vs `base`: why +60 pickups produced -9 successes

| Arm & cell | Succ / 300 (s202/s101/s303) | Diff vs base (2 SE) | Pickups | Lifts >= 20 mm | Lat med (mm) | `|dz|` med (mm) | Within 8 mm | Step 179->250 fix (mm) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `base`, `servo` | 185 (60/60/65) | baseline | 203 | 236 | 3.93 | 1.16 | 220 | +8.78 |
| `base`, `real_like_v1` | 146 (48/48/50) | baseline | 163 | 206 | 5.53 | 1.24 | 182 | +16.72 |
| `base`, `real_like_offset_v1` | 147 (52/46/49) | baseline | 155 | 203 | 5.33 | 4.54 | 167 | +16.49 |
| `base`, `bench_physics_v2` | 142 (50/46/46) | baseline | 166 | 205 | 8.21 | 2.46 | 138 | +3.03 |
| **`base`, all 4 cells** | **620 / 1200 (210/200/210)** | **baseline** | **687** | **850** | **5.75** | **2.35** | **707** | **+11.26** |
| `prev`, `servo` | 165 (48/56/61) | -20 (24.8 s) | 195 | 239 | 4.67 | **3.48** | 224 | +0.31 |
| `prev`, `real_like_v1` | 141 (44/51/46) | -5 (24.5 b) | **183** | 224 | 5.53 | **3.51** | 207 | +4.39 |
| `prev`, `real_like_offset_v1` | 160 (49/57/54) | +13 (24.5 b) | **198** | 225 | 6.43 | 4.65 | 187 | +4.40 |
| `prev`, `bench_physics_v2` | 145 (45/53/47) | **+3 (24.5 b)** | **171** | 207 | **6.09** | 3.27 | **186** | **+10.80** |
| **`prev`, all 4 cells** | **611 / 1200 (186/217/208)** | **-9 (58.8 s)** | **747** | **895** | **5.68** | **3.73** | **804** | **+4.98** |

**Code and telemetry diagnosis of the pickup-vs-success paradox.** Inspecting `CaptureSource.state` (`src/so_arm101_v2/learning/pi05.py`), `lead_features` (`src/so_arm101_v2/simulation/residual_policy.py`), `closure_summary` (`src/so_arm101_v2/simulation/closure.py`), `rollout.py`, and all 2,400 evaluation rollouts of `base` and `prev` explains both halves of the paradox:

| Failure / safety mechanism (of 1,200 rollouts) | `base` (`40k`) | `prev` (`40k`) | Change (`prev - base`) | Step window (median first step) |
|---|---:|---:|---:|---|
| Successes | 620 | 611 | -9 | - |
| Completed pickups | 687 | 747 | **+60** | - |
| Within 8 mm & descended at step 250 | 707 | 804 | **+97** | step 250 |
| Pre-pickup relative-step limiter holds (`limiting_frames > 0`) | 413 | 199 | **-214** | descent / approach |
| Pre-pickup unsafe contact (`steps 150 to 269`) | 38 | 89 | **+51** | median step `297 -> 223` |
| Pre-pickup command-bound clipping (`steps < 150`) | 16 | 87 | **+71** | early survey/descent |
| Total rollouts with `clipping_frames > 0` | 167 | 249 | **+82** | pre `147 -> 215`, post `20 -> 34` |
| **Post-pickup failures (picked up, failed to succeed)** | **67** | **136** | **+69** | all `136` released, `131` settled in square |
| Post-pickup `unsafe_contact_frames > 0` | **45** | **97** | **+52** | **100% at step >= 360** (med `434` vs `436`) |
| Post-pickup `clipping_frames > 0` (`command_bound_violation`) | 20 | 34 | +14 | **100% in steps 270 to 359** (med `345` vs `344`) |

1. **What `prev` fixes:** Appending `executed_norm[t-k] - current_norm[t]` (`k = 1..3`) gives the policy its recent command lead over current joint angles. That lowers offline start-90 loss across all 3 seeds (`2.32e-4` vs `3.26e-4`), cuts pre-pickup relative-step limiter holds in half (`413 -> 199`), improves randomized-physics closure (`8.21 -> 6.09 mm` lateral median, `138 -> 186` within 8 mm, `+3.03 -> +10.80 mm` step-179-to-250 correction), and adds `+60` pickups (`747` vs `687`).
2. **What `prev` breaks:** `closure.py` reports `dz_median_mm = median(|dz|)`, which hides the sign. Reading signed `dz` in `closure_rows` of the 30-rollout held-out suite shows `prev` closes systematically **too low**: signed `dz` median is **`-4.53`, `-4.26`, and `-3.36 mm`** across seeds `202, 101, 303` (`27, 28, 27` of `30` rollouts negative), compared to **`-0.55`, `-1.67`, and `-0.01 mm`** for `base`. On the 100-placement cells, `|dz|` median triples on `servo` (`1.16 -> 3.48 mm`) and `real_like_v1` (`1.24 -> 3.51 mm`). Because the policy tracks too low into the table, pre-pickup unsafe contact during descent (steps `150` to `269`) jumps `38 -> 89`, early command clipping (`< 150`) jumps `16 -> 87`, and **post-pickup `unsafe_contact` during set-down/retreat (100% at step >= 360, median step 436) more than doubles (`45 -> 97`)**, disqualifying `131` rollouts where the cube was actually picked up, carried, released, and settled inside the target square.

---

### 4. Why 100 distinct placements mattered (10-pose suite vs 100-placement suite)

| Arm | Trainer 30 rollouts (10 poses x 3, `servo`) | 100-placement `servo` cell (3 seeds) | Seed spread on 4 cells (of 400) |
|---|---|---|---|
| `base` (`40k`) | `18, 23, 21` = `62 / 90` (`68.9%`) | `60, 60, 65` = `185 / 300` (`61.7%`) | `10` (`210 / 200 / 210`) |
| `bb3e-5_kl10` (`40k`, #1) | `27, 26, 27` = `80 / 90` (`88.9%`) | `65, 63, 65` = `193 / 300` (`64.3%`) | `16` (`228 / 212 / 219`) |
| `80k` | `24, 22, 24` = `70 / 90` (`77.8%`) | `66, 68, 62` = `196 / 300` (`65.3%`) | `23` (`225 / 224 / 202`) |
| `prev` (`40k`) | `24, 25, 21` = `70 / 90` (`77.8%`) | `48, 56, 61` = `165 / 300` (`55.0%`) | `31` (`186 / 217 / 208`) |

On the old 10-placement suite, `prev` beat `base` (`70/90` vs `62/90`) while losing by `-20` on 100 distinct unseen placements (`165/300` vs `185/300`); similarly `bb3e-5_kl10` looked `+20` percentage points ahead on 10 poses (`80/90` vs `62/90`) when its true `servo` margin on 100 placements was `+8` of `300` (`+2.7` percentage points). Moving to 100 distinct placements per cell also collapsed seed-to-seed spread on today's settings to `10` of `400` (`210, 200, 210`), disproving Prediction 5 (`>= 30`).

---

### What this means for the decision

1. **No finished experiment needs redoing.** `gate.json` confirms `lr 1e-4, backbone_lr 1e-5, kl_weight 10, 40,000 steps` (`changed: false`), leaving Experiment 53 intact and replacing Experiment 56's ACT rows directly with Experiment 63's three base runs.
2. **Hyperparameter rules for future ACT runs.** Never pair `backbone_lr = 1e-4` with `lr >= 1e-4` (divergence boundary). `kl_weight` (`1` vs `10`) is irrelevant on the deterministic teacher (consistent with Experiment 61 removing the VAE). `40,000` steps beats `80,000` on cost and randomized-physics generalisation. `backbone_lr = 3e-5` is the one consistent directional signal (`6/6` pairs ahead of `1e-5`, `+39` at `lr 1e-4, KL 10`), worth carrying as a candidate into the faster compact architecture (`d256_ff1024_e2_novae`, Experiment 62).
3. **Do not adopt `prev` as-is.** Command history clearly helps smooth descent (`-214` pre-pickup limiter holds, `+60` pickups, `-2.12 mm` randomized-physics lateral error) but cannot be adopted while it drives the arm `3.4` to `4.5 mm` lower and more than doubles post-pickup set-down `unsafe_contact` (`97` vs `45`).
4. **Do not queue the old-map `teacher_label_arm`.** Experiment 60's rerun showed no pickup drop up to 3 degrees on the old joint map, and Experiment 70 subsequently measured 8 to 17 degree real-arm joint-zero errors and produced the corrected joint map `measured_20261201_so101` (Experiment 77). Spending 40 GPU hours on old-map teacher labels is superseded.

---

### Limits

- **Pre-2026-12-01 joint map and simulation only.** All 60 runs used `so101_servo_lift100_rel30` (scene hash `de39e898`). For physical-arm deployment, this map has been superseded by `measured_20261201_so101` (Experiment 70).
- **Mid-run infrastructure fixes and retries.** Before commit `4336c63` (2026-12-01, bounded `pread` image cache and single staging buffer), 22 early trainings hit WSL2/CUDA `unknown error` crashes and resumed from `scratch.pt` (saved every `2,500` steps); 14 failed twice and were re-queued. Also, 26 runs finished before `metrics.jsonl` logging landed (`0ad8adf`), so 34 of 60 runs have `metrics.jsonl` while all 60 have `heldout_curve.jsonl`, `train.log`, and `result.json`.
- **Binomial floor conservatism.** `lr1e-4_bb3e-5_kl10` beat `base` on every seed and every cell (`+39 / 1200`), and `bb = 3e-5` beat `bb = 1e-5` in all 6 pairs; the binomial floor (`2 SE = 48.86`) blocked replacement, so a real ~3 percentage-point gain from `bb = 3e-5` cannot be ruled out.
- **Unexplained vertical bias in `prev`.** Telemetry proves `prev` closes `3.4` to `4.5 mm` too low and doubles post-pickup set-down `unsafe_contact`, but this experiment did not isolate *why* adding command history shifts `z` downward (e.g., open-loop drift when `lead_features` are non-zero during descent versus teacher demonstrations). Also, the physical runner still does not pass command history.
- **Renumbering artifact and unqueued arm.** `selection.json` and `matrix.json` still record `"experiment": "61"` internally from before the Dec 2 renumbering (`0789b53`). The 6 predictions under `teacher_label_arm` remain `open` because that arm was not queued.

---

### What to run next

1. **Test `backbone_lr = 3e-5` vs `1e-5` on the compact no-VAE ACT (`d256_ff1024_e2_novae`, Experiment 62) on the corrected joint map (`measured_20261201_so101`, Experiment 77).** It was the only consistent sweep win (`6/6` pairs, `+39` pooled, 100% stable) and costs half the GPU time on the compact model.
2. **Keep `40,000` steps as default (do not scale to `80,000`)** unless dataset size increases beyond `capture_v2`'s `7,150` placements.
3. **Only revisit `prev` with a diagnostic check on its downward `dz` bias** (comparing `lead_features` distribution between teacher `capture_v2` and closed-loop rollouts during descent and set-down) before spending more training runs or wiring command history into the real-arm runner.
4. **Update Experiment 56's ACT rows** to Experiment 63's three base runs (`lr1e-4_bb1e-5_kl10_steps40000_s{202,101,303}`), and keep the old-map `teacher_label_arm` unqueued.
