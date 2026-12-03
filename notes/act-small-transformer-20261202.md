# How small can ACT's transformer be without losing accuracy? (2026-12-02)

Experiment 62. Queue: `simulation_code/queue_act_small_transformer_20261202.sh`. Results folder:
`artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/act_small_transformer_20261202` (`report.json`, `report.md`).
Registered predictions: `notes/act-small-transformer-20261202-predictions.json`.

## Why

In our current 51.6M-parameter ACT policy, **40.4M parameters (78%) and ~73% of FLOPs** sit in the transformer
(`dim_model=512, dim_feedforward=3200, 4 encoder + 1 decoder + 4 VAE encoder layers`) on top of an 11.2M ResNet-18
backbone. Experiment 57 found that no attention head has a dedicated role and the decoder's 8 self-attention heads do
nothing; `notes/placement-generalisation-explained.md` showed the task's bottleneck is localizing the 12-25 px cube in
the wrist image, not 40M parameters of transformer capacity.

Shrinking the transformer is only worth adopting if closed-loop accuracy stays intact. This experiment measures a
three-rung transformer scaling ladder (`d256/e4`, `d256/e2`, `d128/e2`, keeping `use_vae=True, kl=10` fixed to isolate
transformer size) plus a fourth combined arm (`d256/e2` + `--no-vae`) to measure the joint speedup immediately.

## Design

Same data, scene, suite, seeds, cells, and 2-SE rule as Experiment 63 (`notes/act-baseline-redo-20261128.md`),
reusing Experiment 63's `lr1e-4_bb1e-5_kl10_steps40000` runs (`s202, s101, s303`) as the shared 51.6M baseline:

- **Data:** `offset_prevcmd_20261118/capture_v2` (7,150 placements, stride 30, `bench_physics_v2`).
- **Scene & eval suite:** `bench_pick_replace_v1_so101_servo_lift100_rel30`, 100 unseen placements (suite seed 41)
  across all 4 cells (`servo`, `servo_real_like_v1`, `servo_real_like_offset_v1`, `servo_bench_physics_v2`),
  replanning every 30 actions -> **1,200 pooled rollouts per arm** (3 seeds: `202, 101, 303`).
- **Arms (40,000 steps, batch 128, bf16, default `SPEED_SWITCHES`, `lr=1e-4, backbone-lr=1e-5`):**
  1. `base` (`d=512, ff=3200, e=4, h=8, vae=on, kl=10`, 51.6M params): reused from Experiment 63.
  2. `d256_ff1024_e4` (`--dim-model 256 --dim-feedforward 1024 --n-encoder-layers 4 --kl-weight 10`, ~19.7M params).
  3. `d256_ff1024_e2` (`--dim-model 256 --dim-feedforward 1024 --n-encoder-layers 2 --kl-weight 10`, ~17.1M params).
  4. `d128_ff512_e2` (`--dim-model 128 --dim-feedforward 512 --n-encoder-layers 2 --n-heads 4 --kl-weight 10`, ~12.4M params).
  5. `d256_ff1024_e2_novae` (`--dim-model 256 --dim-feedforward 1024 --n-encoder-layers 2 --no-vae`, ~13.9M params).

## Decision rule (written before any run)

Using `tools/act_ablation_report.py` (`SE(D) = max(SE_seed, SE_bin)` over 1,200 pooled rollouts):

- **Diverged:** any seed has a non-finite held-out loss, or final held-out start-90 loss $> 10\times$ its minimum.
- **Holds accuracy:** not diverged and pooled difference $D$ vs `base` satisfies $D \ge -2 \cdot \text{SE}(D)$.
- **Selection:** pick the fastest arm (highest median `samples/s`) that holds accuracy.

## Cost

1 rehearsal (~6 min) + 12 trainings (~7.8 GPU-h, faster as transformer shrinks) + 12 cell jobs (~4.8 GPU-h) =
**~12.7 GPU-h** on one RTX 3090 (inserted right behind Experiment 61 at the front of the queue).

## Predictions (registered in `notes/act-small-transformer-20261202-predictions.json`)

1. `d256_ff1024_e4` holds pooled accuracy within $2 \cdot \text{SE}$ of `base` while training at least `1.6x` faster.
2. `d256_ff1024_e2` holds pooled accuracy within $2 \cdot \text{SE}$ of `base` while training at least `1.8x` faster.
3. `d128_ff512_e2` loses accuracy relative to `base` (either drops $> 2 \cdot \text{SE}$ on pooled successes or has higher mean held-out start-90 loss than `d256_ff1024_e2`).
4. `d256_ff1024_e2_novae` is the fastest arm of the five (at least `2.2x` faster than `base`) and holds pooled accuracy within $2 \cdot \text{SE}$ of `base`.
