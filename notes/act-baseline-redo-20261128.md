# The tuned ACT baseline, done properly (2026-11-28)

Experiment 60, a full redo of experiment 51. Queue: `simulation_code/queue_act_baseline_redo_20261128.sh`. Results
folder: `artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/act_baseline_redo_20261128` (`selection.json`,
`matrix.json`, `gate.json`). Everything above "Results" was written before any run started.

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
4. **The 2x2 of experiment 51**, on the chosen setting and length, three seeds: base, previous commands (the last
   three commands as an input), joint offsets (trained on `capture_v3`, random offsets of up to 3 degrees per
   episode), and both. The base arm is the chosen setting's own three runs.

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
- **The 2x2.** A change (previous commands, offsets, both) "helps" a cell if it beats base by more than two standard
  errors there, pooled over seeds. The cells that matter are the two it was built for: real-like servos with offsets
  for the offset arms, randomized physics for previous commands.
- Held-out loss at chunk start 90 is reported beside every count and decides nothing by itself.

## The gate

After the report, `tools/act_baseline_gate.py` writes `gate.json`: the chosen settings and length, whether they differ
from today's, the numbers behind it, and which finished experiments it recommends redoing. Experiments 61 and 62 (the
redos of 58 and 59) read their settings from this file when their jobs start, so they cannot end up on stale
settings. If the settings change, the gate recommends redoing experiment 53; that decision is the user's. Experiment
56's ACT rows are replaced by this experiment's base runs either way.

## What it costs

63 trainings (54 + 3 at double length + 9 for the 2x2, the base arm reused) and 264 evaluation cells of 100
placements, on the one RTX 3090, one job at a time. The measured time is in the Results section once the rehearsal
has run. It blocks the planned experiments 63 to 68 and everything else on that GPU until it finishes. Nothing was
cut to make it fit.

## Predictions (registered in `act-baseline-redo-20261128-predictions.json`)

1. Today's settings stay: no setting beats them by more than two standard errors.
2. At least one setting with learning rate 3e-4 diverges on at least one seed.
3. 80,000 steps does not beat 40,000 by the rule.
4. Neither previous commands nor joint offsets helps in the cell it was built for.
5. The three seeds of today's settings differ by at least 30 successes of 400 between best and worst.

## Results

(not run yet)
