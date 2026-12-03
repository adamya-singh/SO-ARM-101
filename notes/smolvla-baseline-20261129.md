# The SmolVLA baseline, tuned the way the ACT was (2026-11-29)

Experiment 73, a redo of the SmolVLA half of experiment 56. Queue: `simulation_code/queue_vla_baselines_20261129.sh smolvla`.
Results folder: `artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/smolvla_baseline_20261129` (`selection.json`,
`report.json`). Everything above "Results" was written before any run started.

## Why

SmolVLA is a pretrained vision-language-action model (450 M parameters; the vision-language part stays frozen and
about 100 M parameters, the action expert, are trained). Experiment 56 trained it once: one seed, the learning rate
and batch size carried over from October, 30,000 steps, scored on 30 rollouts that are 10 placements tried three
times. It scored 14 of 30 against the ACT's 21 and 24. That comparison does not stand:

- Its held-out loss was still falling when it stopped (2.2e-3 at 27,500 steps, 1.6e-3 at 30,000), and its loss on
  the training data was no lower than on unseen placements (ratio 0.78). It was under-trained, not at its ceiling.
- It had seen 0.96 M samples against the ACT's 5.12 M.
- No setting was ever varied, and there is one seed.

The ACT got a full sweep in experiment 63 (`notes/act-baseline-redo-20261128.md`). The user asked on 2026-11-29 for
SmolVLA and pi0.5 to get the same treatment. This is SmolVLA's; pi0.5's is experiment 74.

## The design

Same data, scene, test placements and rules as experiment 63, so the three models are judged alike:
`offset_prevcmd_20261118/capture_v2` (7,150 placements, a frame every 30 actions, servo strength drawn per episode),
the slow-release 100 mm lift scene on the measured servos.

1. **Sweep.** All 6 combinations of learning rate {3e-5, 1e-4, 3e-4} and batch size {32, 64}, every one at 60,000
   steps on three seeds (202, 101, 303). 18 runs. Batch 64 is two micro-batches of 32 per step, so it fits the same
   memory and sees twice the samples per step. Everything else is experiment 56's: frozen vision-language model,
   warm-up 1,000 steps, cosine schedule to a tenth, random shift 12 px, 10 denoising steps.
2. **Evaluation.** Every policy runs experiment 63's 100 unseen placements (its suite, seed 41) on each of its four
   cells (the measured servos; real-like servos; real-like servos with joint offsets; randomized physics),
   replanning every 30 actions. 1,200 rollouts per setting over its three seeds.
3. **Length.** The chosen setting is also trained at 120,000 steps on the three seeds.
4. **Against the ACT.** The chosen SmolVLA is set beside experiment 63's chosen ACT on the same cells.

Why these two knobs: the learning rate is the setting every fine-tune is most sensitive to, and experiment 56's
curves say the model wanted more samples, which batch size and length both give. Why 60,000 steps: twice experiment
56's length, because that run was still improving; the doubling in step 3 then tests whether 60,000 was enough. This
length is a judgement from one earlier curve, not a measured optimum.

Not in this experiment, on purpose: unfreezing the vision-language model (the trainer has no such mode and SmolVLA's
own recipe keeps it frozen), the number of denoising steps, reinforcement learning on top (experiment 56 gained 5 of
30 from it), and the previous-commands and joint-offset arms of experiment 63 (the trainer supports them for the ACT
only). Each would be its own experiment.

## The rules, written first

They are experiment 63's, applied by `tools/vla_baseline_select.py` with the same code:

- **Which setting.** Settings where any seed diverges are out (a loss that is not finite, or a final held-out loss
  more than ten times its minimum). The rest are ranked by pooled successes over the four cells and three seeds. The
  top setting replaces experiment 56's (learning rate 1e-4, batch 32) only if it beats it by more than two standard
  errors of the difference; the standard error is the larger of the seed-spread one and the binomial one.
- **Ties** go to pickups, then to the lower mean held-out loss.
- **Which length.** 120,000 steps replaces 60,000 by the same rule. The report also says whether the held-out loss
  was still falling by more than 10% over the last quarter of the longer runs on every seed. If it was, the length
  question is not closed and a further doubling is put to the user; it is not queued here.
- **Against the ACT.** One is "ahead" only if it beats the other by more than two standard errors in pooled successes.
- Held-out loss at chunk start 90 is reported beside every count and decides nothing by itself.

## What it costs

21 trainings and 84 evaluation cells of 100 placements, on the one RTX 3090, one job at a time, after experiments 63
to 65. Estimated from experiment 56's log, before any speed work on this trainer:

- Training runs at about 75 samples a second, so a 60,000-step run takes about 7 hours at batch 32 and 14 at batch
  64. The sweep is about 192 hours; the three longer runs are 43 to 85 hours, depending on the batch size chosen.
- A rollout took 14.4 seconds (432 s for 30), so a 100-placement cell is about 24 minutes and the 84 cells about 34
  hours. The cells run in one process; the worker pool built for the ACT's cells does not cover this tool.
- About 11 to 13 days in all. The rehearsal measures both figures; they go in the Results section.

It was queued at the end of the queue on the user's instruction of 2026-11-29, given before this cost was worked
out; the cost was reported to him the same day. Nothing was cut to make it fit. It holds the GPU for that time and
everything queued behind it waits.

## Predictions (registered in `smolvla-baseline-20261129-predictions.json`)

1. A batch-64 setting ranks first and replaces experiment 56's settings by the rule.
2. No setting diverges on any seed.
3. 120,000 steps beats 60,000 by the rule.
4. The ACT is ahead of the chosen SmolVLA by more than two standard errors.
5. The chosen SmolVLA's mean held-out loss at chunk start 90 stays above 5e-4 (the ACT's is about 3e-4).

## Results

### Rehearsal (2026-11-29, tsp 543, passed)

Every path of the queue ran on toy sizes in 2,384 s: two trainings, their cells, the selection, the longer run, the
length choice and the report. One whole 100-placement cell under real-like physics took 1,120.9 s (about 19 minutes)
with a 20-step toy policy, whose every episode ended in a safety invalidation; a trained policy's cell may take
longer. At that figure the 84 cells are about 26 hours, not the 34 estimated above, and the total stays at about 11
to 13 days. The rehearsal does not measure steady training speed (its runs are 20 and 40 steps); the 75 samples a
second is still experiment 56's.

The sweep has not run yet.
