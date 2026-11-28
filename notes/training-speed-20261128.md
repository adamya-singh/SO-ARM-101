# Training speed of the ACT trainer (2026-11-28)

Question: how fast can `tools/vla_finetune.py --model act` run on the RTX 3090 before experiments 66 to 68, without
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

## What changed in the code

- `tools/vla_finetune.py`: the loss readback is deferred (always on, same logged values). New `--speed` flag with
  `channels-last`, `compile`, `fused-adamw`; off by default, recorded in `identity.json` only when used.
- `ACTModel.accelerate` in `src/so_arm101_v2/learning/vla_models.py` implements the first two.
- A 60-step rehearsal with all three switches ran end to end (evals, scratch saves, checkpoint, rollout).

To use: add `--speed channels-last compile fused-adamw` to the trainer line of a queue script. Use it for every run of
an experiment or for none, since fast and plain runs are not the same numbers.

## Evaluation cells

`tools/feature_probes.py run --kind vla` ignores `--workers`: a cell is one process on one core (about 8 to 12 minutes).
The four cells of experiment 58's `test_s202` run at the same time took 871 s against 2,357 s one after another (2.7x).
They did not match the stored cells bit for bit, but neither did one cell re-run alone: 33 to 60 of 100 episodes differ
slightly between any two runs (successes 22 and 22, 70 and 69). The cells are not bit-repeatable today, whatever the
cause, so running four at once stays inside the variation they already have. Not yet wired into a queue script.
