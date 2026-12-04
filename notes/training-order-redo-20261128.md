# Does training order matter? The same test on matched data (2026-11-28)

Experiment 65, a redo of experiment 59. Queue: `simulation_code/queue_training_order_redo_20261128.sh`. Results
folder: `artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/training_order_redo_20261128` (`report.json`).
Everything above "Results" was written before any run started. The question, the arms and the measures are those of
`notes/training-order-20261127.md`; this note says only what changes and why.

## Gate before queueing (2026-12-04)

**Status: `planned` (held, not queued).** Before queueing this experiment:

1. **Match Experiment 64's architecture decision:** decide whether Experiments 64 and 65 should train with the new
   `--no-vae` / smaller-transformer ACT policy (from Experiments 61 and 62) or the old 52M VAE + big-transformer ACT
   policy (from Experiment 63's `gate.json`).
2. **Wait for / chain behind Experiment 64:** Experiment 65's report uses Experiment 64's `test` arm as its full-length
   reference policy, so both experiments must share the same architecture and 65 runs after 64.

`simulation_code/queue_training_order_redo_20261128.sh` enforces this gate and refuses to queue until the choice is
made and the gate is removed.

## Why it is redone

Experiment 59 came out "order hurts": the policy that learned the approach first and the whole pick-up second scored
nothing on soft servos, while the two other orders scored in the thirties. It used the same two captures as
experiment 58, stored at different frame spacings (a frame every 18 actions for the stiff whole demonstrations, every
30 for the rest), two seeds, and experiment 58's test policy as its reference. Experiment 58 is being redone on
matched captures (experiment 64), so its reference goes with it.

There is a second, bigger problem, found when experiment 59 was written up. A run that starts from another run's
weights keeps that run's input scaling. The approach-only data stops at action 250, so in it the episode-progress
input only reaches about half its range. Both arms that begin on approach-only data therefore ran their second half,
on whole demonstrations, with a progress input far outside the range it was scaled for (the 99th percentile of that
input is 0.501 in their statistics and 0.977 in every other run's). The zero that read as "order hurts" may be this
and not the order. Nobody has rerun it fixed, so experiment 59 leaves the question of order untested.

## What changes

- **Stiff whole demonstrations come from `cap2400_s30`**, the capture experiment 64 records, stored every 30 actions
  like the others.
- **One input scaling for every run.** Every first half and every second half is given the statistics file of
  experiment 64, computed once from all three captures, so the reference and every arm here scale their inputs the
  same way. The rehearsal checks that an approach-only run and a mixed run end up with identical statistics.
- **Three seeds** (202, 101, 303).
- **Both replanning intervals** (every 30 and every 90 actions). Experiment 59 ran every 30 only.
- **Settings come from experiment 63's gate**, read when each job starts. Each half is a quarter of the gate's step
  count, which keeps experiment 59's ratio (two halves of 10,000 against a 40,000-step reference).
- **The reference is experiment 64's test policy**, three seeds.
- **Pickups at 15 mm** are reported next to the contract's 20 mm.

The arms are unchanged: approach first then everything; whole pick-up first then everything; everything mixed in both
halves; and, outside the decision, approach first then the whole pick-up only.

## Decision rule (unchanged, now on three seeds)

Successes of 100 on the soft scene, replanning every 30, mean of the three seeds, margin 10.

- **Order helps:** approach-first is at least 10 above mixed and at least 10 above pick-up-first.
- **Order hurts:** approach-first is at least 10 below mixed.
- **No order effect:** anything else.
- If all three arms score under 20 on the soft scene, the rule is read on the stiff scene and the report says so.

## What it costs

9 first halves, 12 second halves and 48 evaluation cells of 100 placements, after experiment 64 on the one RTX 3090.
The measured time is in the Results section once the rehearsal has run. Nothing was cut to make it fit.

## Predictions (registered in `training-order-redo-20261128-predictions.json`)

1. With the scaling fixed, order no longer hurts: approach-first is within 10 of mixed (no order effect).
2. Mixed and pick-up-first are within 10 of each other.
3. Approach-first then pick-up-only still loses the soft-servo approach: under 20 approach successes of 100 on soft
   servos.
4. Mixed at half the training is within 10 of the full-length reference on soft servos, as it was in experiment 59.

## Results

(not run yet)
