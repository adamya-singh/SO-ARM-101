# Training speed of the ACT trainer (2026-11-28)

Question: how fast can `tools/vla_finetune.py --model act` run on the RTX 3090 before experiments 61 to 63, without
changing what is trained. Graph: https://claude.ai/artifact/KkFPrgKfz2kSeDo7SBwGCz (source `notes/training-speed.html`).

## How it was measured

`tools/train_speed_bench.py` runs the trainer's own step (same data stream, shift draws, loss, clipping, AdamW) on
experiment 58's test data at batch 128 with bf16 autocast, one variant per process, 220 steps after an 80-step warm-up.
It stores every step's loss, so a variant is compared with the plain path number by number. The first job after the GPU
has been idle runs about 15% slow; it is thrown away.

## What was found

| Setup | Samples/s | Against the plain path |
|---|---|---|
| Today | 686 | reference; two runs give identical losses |
| Loss and gradient norm read every 20 steps, not every step | 692 | bit-identical |
| + `torch.compile` | 884 | same function, different rounding and noise draws |
| + channels-last + fused AdamW | 893 | same; two runs give identical losses |
| + cuDNN autotune | 892 | not offered: two identical runs give different losses |

- A profile puts the GPU at about 82% busy per step and the data wait at zero, so nothing is left on the CPU side.
  `nvidia-smi` utilisation under WSL reads far lower and is not to be trusted here.
- About 600 precision casts and the frozen batch-norm arithmetic per step are what `torch.compile` removes.
- The compiled and channels-last networks are the same function: in fp32 with dropout off and the same latent noise the
  loss agrees to 1.5e-5 in 62 and the evaluation chunk is identical. Under bf16 the loss moves by about 1e-2 within a
  few steps and the two trajectories then drift apart, as two seeds would. Mean loss over steps 250 to 299: 1.103
  plain, 1.105 fast.
- fp16 autocast is about 10% faster than bf16 on its own but is a different precision, so it was not pursued.
- In-run overhead is small: a held-out score takes 0.3 s and a scratch save 7 s, every 2,500 steps.

## Later the same day

- **CUDA graphs** (`torch.compile` in reduce-overhead mode): 816, 959 and 1,098 samples/s on three runs. It is the same
  function and draws fresh noise each step, but the first run after compiling gave different losses from the next two
  (which matched each other). A queue's first run would differ from the rest, so it is not offered.
- **Two trainings at once** on the GPU: 373 samples/s each, 747 together, against about 900 for one. Slower.
- **`max-autotune`**: 1,051 samples/s with autotune errors in the log; the repo's numerics rule already forbids it.
- **Resume checkpoint** is now copied off the GPU and written in a thread (same file contents), instead of 7 s of idle GPU.
- **On the real trainer**, 5,000 steps of experiment 58's test arm, seed 202, 10 rollouts
  (`speed-ab-*` rehearsal runs in W&B):

| Run | Samples/s | Wall-clock | Held-out start 90 at 5,000 | Rollouts |
|---|---|---|---|---|
| plain | 750 | 1,045 s | 1.01e-3 | 5/10 |
| plain again | 742 | 1,056 s | 1.01e-3 (identical checkpoint) | 5/10 |
| fast | 1,010 | 834 s | 9.7e-4 | 5/10 |

  The two plain runs wrote identical checkpoints and curves, but their rollouts differed slightly (217 and 232 safety
  frames): the rollouts are where the repeatability is lost, not the training.

## What changed in the code

- `tools/vla_finetune.py`: the loss readback is deferred and the scratch save is threaded (always on, same values). New `--speed` flag with
  `channels-last`, `compile`, `fused-adamw`, recorded in `identity.json` as `speed`. **On by default for ACT since the
  evening of 2026-11-28** (the user's decision); `--speed none` is the plain path every earlier run used.
- `ACTModel.accelerate` in `src/so_arm101_v2/learning/vla_models.py` implements the first two.
- A 60-step rehearsal with all three switches ran end to end (evals, scratch saves, checkpoint, rollout).

Nothing needs adding to a queue script. Runs from before the default changed have no `speed` in their identity and
are plain; they are not the same numbers as a default run now, so compare within one path. Resuming a half-finished
plain run needs `--speed none` (the identity check refuses otherwise). A rehearsal of both paths after the change:
1,083 samples/s by default, 772 with `--speed none`.

## Evaluation cells

`tools/feature_probes.py run --kind vla` used to ignore `--workers`: a cell was one process on one core.

**Now** (`probes.run_probe`): with `--workers N > 1` an ACT cell runs in a pool of N processes, each with its own
simulator and its own copy of the network (about 0.8 GB of GPU memory per worker), rows returned in suite order. The
queue scripts already pass `--workers 10`, so they pick this up. `--workers 1` is the old single process; pi0.5 and
SmolVLA checkpoints are kept to one process.

| The four cells of experiment 58's `test_s202` | Wall-clock |
|---|---|
| one process each, one after another (stored) | 2,357 s |
| one process each, all four at once | 871 s |
| 10 workers each, one after another | 533 s |

**Why no run matches another bit for bit.** The wrist frame is rendered by Mesa's D3D12 driver under WSL2, and with
shadows and anti-aliasing both on a few dozen pixels of the 1600x900 frame flicker by one level from render to render
(the same simulator state rendered 60 times gave 35 to 58 distinct frames). The policy is bit-stable on a fixed input
and so is the physics; an episode first diverges at a chunk boundary, where a new frame is read. So 40 to 50 of 100
episodes differ slightly between any two runs of a cell, pooled or not, and the counts move by at most one:

| Cell (control successes / pickups, swap successes) | Stored | Pooled, 10 workers |
|---|---|---|
| execute 90, soft scene | 22 / 25, 70 | 22 / 25, 70 |
| execute 90, stiff scene | 86 / 86, 35 | 86 / 86, 35 |
| execute 30, soft scene | 38 / 42, 77 | 38 / 42, 77 |
| execute 30, stiff scene | 69 / 75, 53 | 68 / 74, 52 |

A sequential re-run of the last cell gave 70 / 75, so one either way is the renderer, not the pool.

Making the render repeatable would need software rendering (4.6x slower per frame and a slightly different image) or
shadows or anti-aliasing off (a different image). Either changes what every stored result was measured under, so
nothing was changed. One loose end: in some placements the first render after a reset differs from the second across
most of the frame, repeatably and under software rendering too. Not investigated.
